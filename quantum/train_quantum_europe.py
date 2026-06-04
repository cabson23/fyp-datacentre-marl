"""
Training script: classical DQN vs quantum DQN across 10 European cities.

Total time: ~19 hours (classical ~2 min, quantum ~19 hours).
Saves per-city results to results/quantum_rl_europe/{city}_{agent_type}.json.

Run in qrl conda env (PennyLane required):
    conda activate qrl
    python train_quantum_europe.py
"""

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

from dc_cooling_env_europe import EuropeanDCCoolingEnv

# PennyLane for quantum agent
import pennylane as qml

# ===============================================================
# CONFIG
# ===============================================================
CITIES = [
    'NO_Oslo', 'SE_Stockholm', 'FR_Paris', 'ES_Madrid', 'DK_Copenhagen',
    'IT_Milan', 'DE_Frankfurt', 'NL_Amsterdam', 'CZ_Prague', 'PL_Warsaw'
]
NUM_EPISODES = 500
EPISODE_LENGTH = 96  # 24 hours at 15-min steps
DATA_DIR = '../sustaindc/dc-rl/data'
OUTPUT_DIR = 'results/quantum_rl_europe'
SEED = 42

# DQN hyperparameters
GAMMA = 0.95
LEARNING_RATE = 0.001
BATCH_SIZE = 32
BUFFER_SIZE = 5000
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.99
TARGET_UPDATE_EVERY = 10

# Quantum circuit config
N_QUBITS = 4
N_LAYERS = 2

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===============================================================
# CLASSICAL DQN AGENT (2x32 MLP, ~1,315 params)
# ===============================================================
class ClassicalQNet(nn.Module):
    def __init__(self, obs_dim=4, n_actions=3):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, n_actions)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# ===============================================================
# QUANTUM DQN AGENT (4-qubit VQC, ~22 params)
# ===============================================================
dev = qml.device('default.qubit', wires=N_QUBITS)


@qml.qnode(dev, interface='torch')
def quantum_circuit(inputs, weights):
    # Angle encoding: each input -> rotation on one qubit
    for i in range(N_QUBITS):
        qml.RY(inputs[i] * np.pi, wires=i)
    
    # Variational layers
    for layer in range(N_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i+1])
        qml.CNOT(wires=[N_QUBITS-1, 0])  # Ring entanglement
    
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class QuantumQNet(nn.Module):
    def __init__(self, obs_dim=4, n_actions=3):
        super().__init__()
        weight_shape = (N_LAYERS, N_QUBITS, 2)
        self.qlayer_weights = nn.Parameter(
            torch.tensor(np.random.uniform(-np.pi, np.pi, weight_shape), dtype=torch.float32)
        )
        # Final classical layer maps 4 qubit outputs to 3 actions
        self.output = nn.Linear(N_QUBITS, n_actions)
    
    def forward(self, x):
        # Process batch
        outputs = []
        for sample in x:
            q_out = quantum_circuit(sample, self.qlayer_weights)
            q_out = torch.stack(q_out)
            outputs.append(q_out)
        q_outs = torch.stack(outputs).float()
        return self.output(q_outs)


# ===============================================================
# DQN AGENT (works with either QNet)
# ===============================================================
class DQNAgent:
    def __init__(self, qnet_class, obs_dim=4, n_actions=3, lr=LEARNING_RATE):
        self.qnet = qnet_class(obs_dim, n_actions)
        self.target_qnet = qnet_class(obs_dim, n_actions)
        self.target_qnet.load_state_dict(self.qnet.state_dict())
        self.optimizer = optim.Adam(self.qnet.parameters(), lr=lr)
        self.memory = deque(maxlen=BUFFER_SIZE)
        self.epsilon = EPSILON_START
        self.n_actions = n_actions
        self.step_count = 0
    
    def act(self, obs, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            q = self.qnet(obs_t)
            return int(q.argmax(dim=1).item())
    
    def remember(self, *args):
        self.memory.append(tuple(args))
    
    def replay(self):
        if len(self.memory) < BATCH_SIZE:
            return None
        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        
        q_values = self.qnet(states).gather(1, actions)
        next_q = self.target_qnet(next_states).max(1, keepdim=True)[0].detach()
        target = rewards + GAMMA * next_q * (1 - dones)
        
        loss = nn.MSELoss()(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())
    
    def update_target(self):
        self.target_qnet.load_state_dict(self.qnet.state_dict())


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===============================================================
# TRAINING LOOP
# ===============================================================
def train_agent(agent, env, num_episodes, agent_name='', city=''):
    """Train an agent on an environment. Returns episode rewards and final metrics."""
    episode_rewards = []
    episode_energies = []
    episode_co2s = []
    episode_violations = []
    
    start_time = time.time()
    
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=SEED + ep)
        total_reward = 0
        total_energy = 0
        total_co2 = 0
        total_violations = 0
        done = False
        
        while not done:
            action = agent.act(obs, training=True)
            next_obs, reward, done, _, info = env.step(action)
            agent.remember(obs, action, reward, next_obs, float(done))
            agent.replay()
            
            obs = next_obs
            total_reward += reward
            total_energy += info['energy_cost']
            total_co2 += info['carbon_cost']
            total_violations += info['violation']
        
        agent.epsilon = max(EPSILON_END, agent.epsilon * EPSILON_DECAY)
        if ep % TARGET_UPDATE_EVERY == 0:
            agent.update_target()
        
        episode_rewards.append(total_reward)
        episode_energies.append(total_energy)
        episode_co2s.append(total_co2)
        episode_violations.append(total_violations)
        
        if (ep + 1) % 25 == 0:
            elapsed = time.time() - start_time
            avg_recent = np.mean(episode_rewards[-25:])
            print(f"  [{city} {agent_name}] Ep {ep+1}/{num_episodes} "
                  f"reward={avg_recent:.2f} eps={agent.epsilon:.3f} elapsed={elapsed:.0f}s")
    
    elapsed = time.time() - start_time
    return {
        'episode_rewards': episode_rewards,
        'episode_energies': episode_energies,
        'episode_co2s': episode_co2s,
        'episode_violations': episode_violations,
        'final_avg_reward': float(np.mean(episode_rewards[-50:])),
        'final_avg_energy': float(np.mean(episode_energies[-50:])),
        'final_avg_co2': float(np.mean(episode_co2s[-50:])),
        'final_avg_violations': float(np.mean(episode_violations[-50:])),
        'training_time_sec': elapsed,
        'n_parameters': count_parameters(agent.qnet),
    }


# ===============================================================
# BASELINE: Do-nothing policy for comparison
# ===============================================================
def evaluate_baseline(env, num_episodes=50):
    """Always action=1 (maintain setpoint). Provides reference."""
    rewards, energies, co2s, violations = [], [], [], []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=SEED + ep + 10000)  # Different seeds from training
        total_r, total_e, total_c, total_v = 0, 0, 0, 0
        done = False
        while not done:
            obs, r, done, _, info = env.step(1)  # do-nothing action
            total_r += r
            total_e += info['energy_cost']
            total_c += info['carbon_cost']
            total_v += info['violation']
        rewards.append(total_r)
        energies.append(total_e)
        co2s.append(total_c)
        violations.append(total_v)
    return {
        'baseline_avg_reward': float(np.mean(rewards)),
        'baseline_avg_energy': float(np.mean(energies)),
        'baseline_avg_co2': float(np.mean(co2s)),
        'baseline_avg_violations': float(np.mean(violations)),
    }


# ===============================================================
# MAIN
# ===============================================================
def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    random.seed(SEED)
    
    overall_start = time.time()
    all_results = {}
    
    for city_idx, city in enumerate(CITIES):
        print(f"\n{'='*60}")
        print(f"City {city_idx+1}/{len(CITIES)}: {city}")
        print(f"{'='*60}")
        
        city_results = {'city': city, 'num_episodes': NUM_EPISODES}
        
        # Baseline
        env = EuropeanDCCoolingEnv(city=city, data_dir=DATA_DIR, episode_length=EPISODE_LENGTH)
        print(f"\n  Evaluating baseline (do-nothing)...")
        city_results['baseline'] = evaluate_baseline(env)
        print(f"  Baseline avg reward: {city_results['baseline']['baseline_avg_reward']:.2f}")
        
        # Classical DQN
        print(f"\n  Training Classical DQN...")
        env = EuropeanDCCoolingEnv(city=city, data_dir=DATA_DIR, episode_length=EPISODE_LENGTH)
        agent = DQNAgent(ClassicalQNet)
        city_results['classical'] = train_agent(agent, env, NUM_EPISODES, 'classical', city)
        print(f"  Classical: {city_results['classical']['final_avg_reward']:.2f} reward, "
              f"{city_results['classical']['n_parameters']} params, "
              f"{city_results['classical']['training_time_sec']:.1f}s")
        
        # Quantum DQN
        print(f"\n  Training Quantum DQN (this takes ~2 hours)...")
        env = EuropeanDCCoolingEnv(city=city, data_dir=DATA_DIR, episode_length=EPISODE_LENGTH)
        agent = DQNAgent(QuantumQNet)
        city_results['quantum'] = train_agent(agent, env, NUM_EPISODES, 'quantum', city)
        print(f"  Quantum: {city_results['quantum']['final_avg_reward']:.2f} reward, "
              f"{city_results['quantum']['n_parameters']} params, "
              f"{city_results['quantum']['training_time_sec']:.1f}s")
        
        # Save per-city results immediately (in case training stops mid-way)
        out_path = os.path.join(OUTPUT_DIR, f'{city}.json')
        with open(out_path, 'w') as f:
            json.dump(city_results, f, indent=2)
        print(f"  Saved to {out_path}")
        
        all_results[city] = city_results
        
        elapsed_total = time.time() - overall_start
        print(f"\n  Total elapsed: {elapsed_total/3600:.1f} hours")
    
    # Save combined results
    with open(os.path.join(OUTPUT_DIR, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    total_time = time.time() - overall_start
    print(f"\n{'='*60}")
    print(f"DONE! Total time: {total_time/3600:.1f} hours")
    print(f"Results saved to {OUTPUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
