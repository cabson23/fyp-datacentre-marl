"""
Quantum DQN Agent
=================
DQN agent using a Variational Quantum Circuit (VQC) as the Q-function
approximator, implemented with PennyLane and PyTorch.

The quantum circuit replaces the classical neural network:
    - 4 qubits (one per input feature)
    - Angle encoding: RY(arctan(x)) on each qubit
    - Variational layers: RY + RZ rotations + CNOT entanglement ring
    - Measurement: Pauli-Z expectation on first 3 qubits → 3 Q-values

References:
    - Kwak et al. (2021) "Introduction to QRL: Theory and PennyLane Implementation"
    - Chen et al. (2020) "Variational Quantum Circuits for Deep RL" (IEEE Access)
    - Nengroo et al. (2025) "Continuous Variable QRL for HVAC Control" (Energy and AI)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False
    print("WARNING: PennyLane not installed. Install with: pip install pennylane")


class QuantumQNetwork(nn.Module):
    """
    Variational Quantum Circuit as a Q-value function approximator.
    
    Architecture:
        Input(4) → Angle Encoding (4 qubits)
                  → [Variational Layer × n_layers]
                  → Measure ⟨Z⟩ on qubits 0,1,2 → scale → Q-values(3)
    
    Each variational layer consists of:
        1. RY(θ) + RZ(φ) rotation on each qubit (8 params per layer)
        2. CNOT ring: qubit 0→1, 1→2, 2→3, 3→0 (entanglement)
    
    Total parameters: n_layers × 8 + 3 (output scaling) + 3 (output bias)
        - 2 layers: 22 parameters
        - 3 layers: 30 parameters
    
    Compare with classical: ~1,315 parameters
    """
    
    def __init__(self, n_qubits=4, n_actions=3, n_layers=2):
        super().__init__()
        
        if not PENNYLANE_AVAILABLE:
            raise ImportError("PennyLane is required for QuantumQNetwork")
        
        self.n_qubits = n_qubits
        self.n_actions = n_actions
        self.n_layers = n_layers
        
        # Quantum device (default.qubit is PennyLane's built-in simulator)
        self.dev = qml.device("default.qubit", wires=n_qubits)
        
        # Variational parameters: 2 rotations per qubit per layer (RY + RZ)
        n_var_params = n_layers * n_qubits * 2
        self.var_params = nn.Parameter(torch.randn(n_var_params) * 0.1)
        
        # Output scaling and bias (learnable, applied after measurement)
        # This helps map [-1, 1] expectation values to useful Q-value ranges
        self.output_scale = nn.Parameter(torch.ones(n_actions))
        self.output_bias = nn.Parameter(torch.zeros(n_actions))
        
        # Build the quantum circuit as a QNode
        self.qnode = qml.QNode(self._circuit, self.dev, interface="torch")
        
    def _circuit(self, inputs, var_params):
        """
        Quantum circuit definition.
        
        Args:
            inputs: Tensor of shape (4,) - normalised state features
            var_params: Tensor of variational parameters
        """
        n_qubits = self.n_qubits
        
        # --- ENCODING LAYER ---
        # Angle encoding: map each input to a rotation angle
        # Using arctan to bound the encoding to [-π/2, π/2]
        for i in range(n_qubits):
            qml.RY(torch.arctan(inputs[i]), wires=i)
        
        # --- VARIATIONAL LAYERS ---
        param_idx = 0
        for layer in range(self.n_layers):
            # Parametrised rotations
            for i in range(n_qubits):
                qml.RY(var_params[param_idx], wires=i)
                param_idx += 1
                qml.RZ(var_params[param_idx], wires=i)
                param_idx += 1
            
            # Entangling CNOT ring
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
        
        # --- MEASUREMENT ---
        # Measure Pauli-Z expectation on first n_actions qubits
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_actions)]
    
    def forward(self, x):
        """
        Forward pass through the quantum circuit.
        
        Args:
            x: Tensor of shape (batch_size, 4) or (4,)
            
        Returns:
            Q-values of shape (batch_size, 3) or (3,)
        """
        if x.dim() == 1:
            # Single sample
            raw = self.qnode(x, self.var_params)
            raw = torch.stack(raw)
            return raw * self.output_scale + self.output_bias
        
        # Batch processing (quantum circuits process one sample at a time)
        batch_results = []
        for i in range(x.shape[0]):
            raw = self.qnode(x[i], self.var_params)
            raw = torch.stack(raw)
            batch_results.append(raw)
        
        batch_q = torch.stack(batch_results)
        return batch_q * self.output_scale + self.output_bias
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class QuantumDQNAgent:
    """
    DQN agent using a Variational Quantum Circuit as the policy network.
    
    Same DQN algorithm as ClassicalDQNAgent, but the neural network
    is replaced with a quantum circuit. This allows direct comparison
    of the two approaches under identical training conditions.
    """
    
    def __init__(
        self,
        state_dim=4,
        action_dim=3,
        n_qubits=4,
        n_layers=2,
        lr=5e-3,           # Higher LR for quantum (fewer params, different landscape)
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.99,
        buffer_size=10000,
        batch_size=32,      # Smaller batch for quantum (slower per sample)
        target_update_freq=10,
        seed=42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # Networks
        self.q_network = QuantumQNetwork(n_qubits, action_dim, n_layers)
        self.target_network = QuantumQNetwork(n_qubits, action_dim, n_layers)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.buffer = deque(maxlen=buffer_size)
        
        self.train_steps = 0
        self.n_params = self.q_network.count_parameters()
        print(f"Quantum DQN: {self.n_params} trainable parameters "
              f"({n_qubits} qubits, {n_layers} layers)")
    
    def act(self, state, training=True):
        """Epsilon-greedy action selection."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_t = torch.FloatTensor(state)
            q_values = self.q_network(state_t)
            return q_values.argmax().item()
    
    def store(self, state, action, reward, next_state, done):
        """Store transition in replay buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def train_step(self):
        """Perform one training step."""
        if len(self.buffer) < self.batch_size:
            return None
        
        # Sample batch
        batch = random.sample(self.buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        
        # Current Q-values
        q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        # Target Q-values
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1)[0]
            targets = rewards + self.gamma * next_q * (1 - dones)
        
        # Update
        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.train_steps += 1
        
        # Update target network
        if self.train_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return loss.item()
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save(self, path):
        """Save model weights."""
        torch.save({
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "train_steps": self.train_steps,
        }, path)
    
    def load(self, path):
        """Load model weights."""
        checkpoint = torch.load(path, map_location="cpu")
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.train_steps = checkpoint["train_steps"]
























