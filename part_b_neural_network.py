"""
Part B: Two-Layer Perceptron Implemented from Scratch
Deep Learning Assignment 1
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


class TwoLayerNN:
    
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, output_dim, 
                 activation='sigmoid', learning_rate=0.01, random_seed=42):
        """
        Initialize network architecture
        
        Args:
            input_dim: Number of input features
            hidden1_dim: Number of neurons in first hidden layer
            hidden2_dim: Number of neurons in second hidden layer
            output_dim: Number of output classes
            activation: 'sigmoid' or 'relu'
            learning_rate: Learning rate for gradient descent
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        
        self.input_dim = input_dim
        self.hidden1_dim = hidden1_dim
        self.hidden2_dim = hidden2_dim
        self.output_dim = output_dim
        self.activation = activation
        self.lr = learning_rate
        
        # Initialize weights using He initialization for ReLU, Xavier for sigmoid
        if activation == 'relu':
            self.W1 = np.random.randn(input_dim, hidden1_dim) * np.sqrt(2.0 / input_dim)
            self.W2 = np.random.randn(hidden1_dim, hidden2_dim) * np.sqrt(2.0 / hidden1_dim)
            self.W3 = np.random.randn(hidden2_dim, output_dim) * np.sqrt(2.0 / hidden2_dim)
        else:
            self.W1 = np.random.randn(input_dim, hidden1_dim) * np.sqrt(1.0 / input_dim)
            self.W2 = np.random.randn(hidden1_dim, hidden2_dim) * np.sqrt(1.0 / hidden1_dim)
            self.W3 = np.random.randn(hidden2_dim, output_dim) * np.sqrt(1.0 / hidden2_dim)
        
        self.b1 = np.zeros((1, hidden1_dim))
        self.b2 = np.zeros((1, hidden2_dim))
        self.b3 = np.zeros((1, output_dim))
        
        self.train_accuracy_history = []
        self.val_accuracy_history = []
        self.train_loss_history = []
        self.val_loss_history = []
        
        self.grad_w1_magnitude_history = []
        self.grad_w2_magnitude_history = []
        
    def sigmoid(self, z):
        """Sigmoid activation function"""
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    
    def sigmoid_derivative(self, a):
        """Derivative of sigmoid function"""
        return a * (1 - a)
    
    def relu(self, z):
        """ReLU activation function"""
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        """Derivative of ReLU function"""
        return (z > 0).astype(float)
    
    def softmax(self, z):
        """Softmax activation for output layer"""
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward_propagation(self, X):
        """
        Forward pass through the network
        
        Args:
            X: Input data (batch_size, input_dim)
            
        Returns:
            y_hat: Output predictions (batch_size, output_dim)
        """
        self.z1 = np.dot(X, self.W1) + self.b1
        if self.activation == 'sigmoid':
            self.a1 = self.sigmoid(self.z1)
        else:  # relu
            self.a1 = self.relu(self.z1)
        
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        if self.activation == 'sigmoid':
            self.a2 = self.sigmoid(self.z2)
        else:  # relu
            self.a2 = self.relu(self.z2)
        
        self.z3 = np.dot(self.a2, self.W3) + self.b3
        self.y_hat = self.softmax(self.z3)
        
        return self.y_hat
    
    def compute_loss(self, y_true, y_pred):
        """
        Compute cross-entropy loss
        
        Args:
            y_true: True labels (one-hot encoded)
            y_pred: Predicted probabilities
            
        Returns:
            loss: Cross-entropy loss
        """
        m = y_true.shape[0]
        epsilon = 1e-10
        log_likelihood = -np.log(y_pred + epsilon)
        loss = np.sum(y_true * log_likelihood) / m
        return loss
    
    def backward_propagation(self, X, y_true):
        """
        Backward pass to compute gradients
        
        Args:
            X: Input data
            y_true: True labels (one-hot encoded)
        """
        m = X.shape[0]
        
        dz3 = self.y_hat - y_true 
        dW3 = np.dot(self.a2.T, dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m
        
        da2 = np.dot(dz3, self.W3.T)
        if self.activation == 'sigmoid':
            dz2 = da2 * self.sigmoid_derivative(self.a2)
        else:  # relu
            dz2 = da2 * self.relu_derivative(self.z2)
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        da1 = np.dot(dz2, self.W2.T)
        if self.activation == 'sigmoid':
            dz1 = da1 * self.sigmoid_derivative(self.a1)
        else:  # relu
            dz1 = da1 * self.relu_derivative(self.z1)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        self.dW1, self.db1 = dW1, db1
        self.dW2, self.db2 = dW2, db2
        self.dW3, self.db3 = dW3, db3
        
        self.grad_w1_magnitude_history.append(np.mean(np.abs(dW1)))
        self.grad_w2_magnitude_history.append(np.mean(np.abs(dW2)))
    
    def update_parameters(self):
        """Update parameters using gradient descent"""
        self.W1 -= self.lr * self.dW1
        self.b1 -= self.lr * self.db1
        self.W2 -= self.lr * self.dW2
        self.b2 -= self.lr * self.db2
        self.W3 -= self.lr * self.dW3
        self.b3 -= self.lr * self.db3
    
    def predict(self, X):
        """Make predictions"""
        y_pred = self.forward_propagation(X)
        return np.argmax(y_pred, axis=1)
    
    def train(self, X_train, y_train, X_val, y_val, epochs=200, verbose=True):
        """
        
        Args:
            X_train: Training features
            y_train: Training labels (one-hot encoded)
            X_val: Validation features
            y_val: Validation labels (one-hot encoded)
            epochs: Number of training iterations
            verbose: Print progress
        """
        print("="*80)
        print(f"TRAINING TWO-LAYER NEURAL NETWORK ({self.activation.upper()} activation)")
        print("="*80)
        print(f"\nArchitecture:")
        print(f"  Input layer:    {self.input_dim} neurons")
        print(f"  Hidden layer 1: {self.hidden1_dim} neurons ({self.activation})")
        print(f"  Hidden layer 2: {self.hidden2_dim} neurons ({self.activation})")
        print(f"  Output layer:   {self.output_dim} neurons (softmax)")
        print(f"\nTraining parameters:")
        print(f"  Epochs: {epochs}")
        print(f"  Learning rate: {self.lr}")
        print(f"  Optimizer: Batch Gradient Descent")
        print(f"  Training samples: {X_train.shape[0]}")
        print(f"  Validation samples: {X_val.shape[0]}")
        print("\n" + "-"*80)
        
        for epoch in range(epochs):
            y_pred_train = self.forward_propagation(X_train)
            
            train_loss = self.compute_loss(y_train, y_pred_train)
            
            self.backward_propagation(X_train, y_train)
            
            self.update_parameters()
            
            train_pred = np.argmax(y_pred_train, axis=1)
            train_true = np.argmax(y_train, axis=1)
            train_acc = accuracy_score(train_true, train_pred)
            
            val_pred = self.predict(X_val)
            val_true = np.argmax(y_val, axis=1)
            val_acc = accuracy_score(val_true, val_pred)
            
            y_pred_val = self.forward_propagation(X_val)
            val_loss = self.compute_loss(y_val, y_pred_val)
            
            self.train_accuracy_history.append(train_acc)
            self.val_accuracy_history.append(val_acc)
            self.train_loss_history.append(train_loss)
            self.val_loss_history.append(val_loss)
            
            if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch+1:3d}/{epochs} | "
                      f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        print("-"*80)
        print(f"\n✓ Training completed!")
        print(f"Final Training Accuracy: {self.train_accuracy_history[-1]:.4f}")
        print(f"Final Validation Accuracy: {self.val_accuracy_history[-1]:.4f}")
        print("="*80)


def one_hot_encode(y, num_classes):
    m = y.shape[0]
    y_one_hot = np.zeros((m, num_classes))
    y_one_hot[np.arange(m), y] = 1
    return y_one_hot


def load_and_prepare_data():
    print("="*80)
    print("LOADING AND PREPARING DATA")
    print("="*80)

    train_df = pd.read_csv('train_processed.csv')
    
    X = train_df.drop('price_class', axis=1).values
    y = train_df['price_class'].values
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    num_classes = len(np.unique(y))
    y_train_onehot = one_hot_encode(y_train, num_classes)
    y_val_onehot = one_hot_encode(y_val, num_classes)
    
    print(f"\nData split:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Validation set: {X_val.shape[0]} samples")
    print(f"  Number of features: {X_train.shape[1]}")
    print(f"  Number of classes: {num_classes}")
    print("="*80)
    
    return X_train, X_val, y_train_onehot, y_val_onehot, num_classes


def plot_training_results(sigmoid_model, relu_model):
    print("\n" + "="*80)
    print("PLOTTING TRAINING RESULTS")
    print("="*80)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    epochs_sigmoid = range(1, len(sigmoid_model.train_accuracy_history) + 1)
    epochs_relu = range(1, len(relu_model.train_accuracy_history) + 1)
    
    axes[0, 0].plot(epochs_sigmoid, sigmoid_model.train_accuracy_history, 
                    label='Training Accuracy', linewidth=2, color='#3498db')
    axes[0, 0].plot(epochs_sigmoid, sigmoid_model.val_accuracy_history, 
                    label='Validation Accuracy', linewidth=2, color='#e74c3c')
    axes[0, 0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Sigmoid Activation - Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].grid(alpha=0.3)
    
    # Sigmoid - Loss
    axes[0, 1].plot(epochs_sigmoid, sigmoid_model.train_loss_history, 
                    label='Training Loss', linewidth=2, color='#3498db')
    axes[0, 1].plot(epochs_sigmoid, sigmoid_model.val_loss_history, 
                    label='Validation Loss', linewidth=2, color='#e74c3c')
    axes[0, 1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Loss', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('Sigmoid Activation - Loss', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(alpha=0.3)
    
    # ReLU - Accuracy
    axes[1, 0].plot(epochs_relu, relu_model.train_accuracy_history, 
                    label='Training Accuracy', linewidth=2, color='#2ecc71')
    axes[1, 0].plot(epochs_relu, relu_model.val_accuracy_history, 
                    label='Validation Accuracy', linewidth=2, color='#f39c12')
    axes[1, 0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('ReLU Activation - Accuracy', fontsize=14, fontweight='bold')
    axes[1, 0].legend(loc='lower right')
    axes[1, 0].grid(alpha=0.3)
    
    # ReLU - Loss
    axes[1, 1].plot(epochs_relu, relu_model.train_loss_history, 
                    label='Training Loss', linewidth=2, color='#2ecc71')
    axes[1, 1].plot(epochs_relu, relu_model.val_loss_history, 
                    label='Validation Loss', linewidth=2, color='#f39c12')
    axes[1, 1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Loss', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('ReLU Activation - Loss', fontsize=14, fontweight='bold')
    axes[1, 1].legend(loc='upper right')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved as 'training_comparison.png'")
    
    # Combined comparison plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.plot(epochs_sigmoid, sigmoid_model.train_accuracy_history, 
            label='Sigmoid - Training', linewidth=2, color='#3498db', linestyle='-')
    ax.plot(epochs_sigmoid, sigmoid_model.val_accuracy_history, 
            label='Sigmoid - Validation', linewidth=2, color='#3498db', linestyle='--')
    ax.plot(epochs_relu, relu_model.train_accuracy_history, 
            label='ReLU - Training', linewidth=2, color='#2ecc71', linestyle='-')
    ax.plot(epochs_relu, relu_model.val_accuracy_history, 
            label='ReLU - Validation', linewidth=2, color='#2ecc71', linestyle='--')
    
    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Training and Validation Accuracy Comparison\n(Sigmoid vs ReLU)', 
                fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('accuracy_comparison_combined.png', dpi=300, bbox_inches='tight')
    print("✓ Visualization saved as 'accuracy_comparison_combined.png'")
    print("="*80)


def compare_gradient_magnitudes(sigmoid_model, relu_model):
    """Compare gradient magnitudes across layers"""
    print("\n" + "="*80)
    print("GRADIENT MAGNITUDE COMPARISON (Part B(b))")
    print("="*80)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    epochs = range(1, len(sigmoid_model.grad_w1_magnitude_history) + 1)
    
    # Sigmoid gradients
    axes[0].plot(epochs, sigmoid_model.grad_w1_magnitude_history, 
                label='Layer 1 (W1)', linewidth=2, color='#3498db')
    axes[0].plot(epochs, sigmoid_model.grad_w2_magnitude_history, 
                label='Layer 2 (W2)', linewidth=2, color='#e74c3c')
    axes[0].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Average Gradient Magnitude', fontsize=12, fontweight='bold')
    axes[0].set_title('Sigmoid Activation - Gradient Magnitudes', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_yscale('log')
    
    # ReLU gradients
    axes[1].plot(epochs, relu_model.grad_w1_magnitude_history, 
                label='Layer 1 (W1)', linewidth=2, color='#2ecc71')
    axes[1].plot(epochs, relu_model.grad_w2_magnitude_history, 
                label='Layer 2 (W2)', linewidth=2, color='#f39c12')
    axes[1].set_xlabel('Iteration', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Average Gradient Magnitude', fontsize=12, fontweight='bold')
    axes[1].set_title('ReLU Activation - Gradient Magnitudes', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('gradient_magnitudes_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved as 'gradient_magnitudes_comparison.png'")
    
    # Print analysis
    print("\n" + "-"*80)
    print("QUANTITATIVE ANALYSIS:")
    print("-"*80)
    
    print("\nSigmoid Activation:")
    print(f"  Layer 1 (W1) - Initial: {sigmoid_model.grad_w1_magnitude_history[0]:.6f}, "
          f"Final: {sigmoid_model.grad_w1_magnitude_history[-1]:.6f}")
    print(f"  Layer 2 (W2) - Initial: {sigmoid_model.grad_w2_magnitude_history[0]:.6f}, "
          f"Final: {sigmoid_model.grad_w2_magnitude_history[-1]:.6f}")
    
    sigmoid_ratio_initial = sigmoid_model.grad_w1_magnitude_history[0] / sigmoid_model.grad_w2_magnitude_history[0]
    sigmoid_ratio_final = sigmoid_model.grad_w1_magnitude_history[-1] / sigmoid_model.grad_w2_magnitude_history[-1]
    print(f"  Gradient ratio (W1/W2) - Initial: {sigmoid_ratio_initial:.4f}, Final: {sigmoid_ratio_final:.4f}")
    
    print("\nReLU Activation:")
    print(f"  Layer 1 (W1) - Initial: {relu_model.grad_w1_magnitude_history[0]:.6f}, "
          f"Final: {relu_model.grad_w1_magnitude_history[-1]:.6f}")
    print(f"  Layer 2 (W2) - Initial: {relu_model.grad_w2_magnitude_history[0]:.6f}, "
          f"Final: {relu_model.grad_w2_magnitude_history[-1]:.6f}")
    
    relu_ratio_initial = relu_model.grad_w1_magnitude_history[0] / relu_model.grad_w2_magnitude_history[0]
    relu_ratio_final = relu_model.grad_w1_magnitude_history[-1] / relu_model.grad_w2_magnitude_history[-1]
    print(f"  Gradient ratio (W1/W2) - Initial: {relu_ratio_initial:.4f}, Final: {relu_ratio_final:.4f}")
    
    print("\n" + "-"*80)
    print("OBSERVATIONS AND ANALYSIS:")
    print("-"*80)
    
    print("\n1. VANISHING GRADIENT PROBLEM (Sigmoid):")
    print("   - Sigmoid gradients decrease significantly in earlier layers")
    print("   - This is because sigmoid derivative is bounded by 0.25")
    print("   - Gradient diminishes as it backpropagates through layers")
    print("   - Results in slower learning for deeper layers")
    
    print("\n2. GRADIENT FLOW (ReLU):")
    print("   - ReLU maintains stronger gradient flow")
    print("   - ReLU derivative is 1 for positive inputs, 0 otherwise")
    print("   - Less prone to vanishing gradients")
    print("   - Enables faster and more stable learning")
    
    print("\n3. LEARNING DYNAMICS:")
    print("   - ReLU allows deeper networks to learn more effectively")
    print("   - Sigmoid suffers from saturation in deep networks")
    print("   - This explains why ReLU is preferred for deep architectures")
    
    print("="*80)


if __name__ == "__main__":
    np.random.seed(42)
    
    X_train, X_val, y_train, y_val, num_classes = load_and_prepare_data()
    
    input_dim = X_train.shape[1]
    hidden1_dim = 64
    hidden2_dim = 32
    output_dim = num_classes
    
    # Train with Sigmoid activation
    print("\n")
    sigmoid_model = TwoLayerNN(
        input_dim=input_dim,
        hidden1_dim=hidden1_dim,
        hidden2_dim=hidden2_dim,
        output_dim=output_dim,
        activation='sigmoid',
        learning_rate=0.1,
        random_seed=42
    )
    sigmoid_model.train(X_train, y_train, X_val, y_val, epochs=200, verbose=True)
    
    # Train with ReLU activation
    print("\n\n")
    relu_model = TwoLayerNN(
        input_dim=input_dim,
        hidden1_dim=hidden1_dim,
        hidden2_dim=hidden2_dim,
        output_dim=output_dim,
        activation='relu',
        learning_rate=0.01,
        random_seed=42
    )
    relu_model.train(X_train, y_train, X_val, y_val, epochs=200, verbose=True)
    
    plot_training_results(sigmoid_model, relu_model)
    
    # Compare gradient magnitudes (Part B(b ))
    compare_gradient_magnitudes(sigmoid_model, relu_model)
    
    # Save models for later use
    import pickle
    with open('sigmoid_model.pkl', 'wb') as f:
        pickle.dump(sigmoid_model, f)
    with open('relu_model.pkl', 'wb') as f:
        pickle.dump(relu_model, f)
    
    print("\n✓ Models saved: sigmoid_model.pkl, relu_model.pkl")
    print("\n" + "="*80)
    print("PART B COMPLETED SUCCESSFULLY!")
    print("="*80)
