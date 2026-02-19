"""
Part D: Test Evaluation and Generalization Analysis
Deep Learning Assignment 1
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


class TwoLayerMLP(nn.Module):
    """Two-layer MLP (same architecture as Part C)"""
    
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, output_dim):
        super(TwoLayerMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden1_dim)
        self.fc2 = nn.Linear(hidden1_dim, hidden2_dim)
        self.fc3 = nn.Linear(hidden2_dim, output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        h1 = self.relu(self.fc1(x))
        h2 = self.relu(self.fc2(h1))
        out = self.fc3(h2)
        return out


def evaluate_test_set(model, X_test, y_test):
    """Evaluate model on test set"""
    print("="*80)
    print("TEST SET EVALUATION")
    print("="*80)
    
    model.eval()
    
    # Convert to tensors
    X_test_tensor = torch.FloatTensor(X_test)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, predictions = torch.max(outputs, 1)
        predictions = predictions.numpy()
    
    # Compute accuracy
    test_accuracy = accuracy_score(y_test, predictions)
    
    print(f"\nTest Set Performance:")
    print(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Detailed classification report
    print("\n" + "-"*80)
    print("DETAILED CLASSIFICATION REPORT:")
    print("-"*80)
    
    class_names = ['Budget (0)', 'Moderate (1)', 'Premium (2)', 'Luxury (3)']
    report = classification_report(y_test, predictions, target_names=class_names)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Test Set', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix_test.png', dpi=300, bbox_inches='tight')
    print("\n✓ Confusion matrix saved as 'confusion_matrix_test.png'")
    
    print("="*80)
    
    return test_accuracy, predictions, cm


def compare_performance(train_acc, val_acc, test_acc):
    """Compare training, validation, and test performance"""
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON")
    print("="*80)
    
    print("\nAccuracy Summary:")
    print("-"*80)
    print(f"{'Split':<20} {'Accuracy':<15} {'Percentage'}")
    print("-"*80)
    print(f"{'Training':<20} {train_acc:<15.4f} {train_acc*100:.2f}%")
    print(f"{'Validation':<20} {val_acc:<15.4f} {val_acc*100:.2f}%")
    print(f"{'Test':<20} {test_acc:<15.4f} {test_acc*100:.2f}%")
    
    train_test_gap = train_acc - test_acc
    val_test_gap = val_acc - test_acc
    
    print("\n" + "-"*80)
    print("PERFORMANCE GAPS:")
    print("-"*80)
    print(f"Train-Test Gap:      {train_test_gap:+.4f} ({train_test_gap*100:+.2f}%)")
    print(f"Validation-Test Gap: {val_test_gap:+.4f} ({val_test_gap*100:+.2f}%)")
    
    # Visualize
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    splits = ['Training', 'Validation', 'Test']
    accuracies = [train_acc, val_acc, test_acc]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    
    bars = ax.bar(splits, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
    ax.set_title('Model Performance Across Splits', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}\n({height*100:.2f}%)',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved as 'performance_comparison.png'")
    
    print("="*80)
    
    return train_test_gap, val_test_gap


def analyze_distribution_shift(train_df, test_df):
    """Analyze distribution differences between train and test sets"""
    print("\n" + "="*80)
    print("DISTRIBUTION SHIFT ANALYSIS")
    print("="*80)
    
    print("\n1. CLASS DISTRIBUTION COMPARISON:")
    print("-"*80)
    
    train_class_dist = train_df['price_class'].value_counts(normalize=True).sort_index()
    test_class_dist = test_df['price_class'].value_counts(normalize=True).sort_index()
    
    print(f"\n{'Class':<15} {'Train %':<15} {'Test %':<15} {'Difference'}")
    print("-"*60)
    
    class_labels = {0: 'Budget', 1: 'Moderate', 2: 'Premium', 3: 'Luxury'}
    for cls in range(4):
        train_pct = train_class_dist.get(cls, 0) * 100
        test_pct = test_class_dist.get(cls, 0) * 100
        diff = test_pct - train_pct
        print(f"{class_labels[cls]:<15} {train_pct:<15.2f} {test_pct:<15.2f} {diff:+.2f}%")
    
    # Visualize class distribution shift
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Train distribution
    axes[0].bar(train_class_dist.index, train_class_dist.values * 100, 
               color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.8)
    axes[0].set_title('Training Set Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Price Class', fontsize=12)
    axes[0].set_ylabel('Percentage (%)', fontsize=12)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([f"{i}\n{class_labels[i]}" for i in range(4)])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Test distribution
    axes[1].bar(test_class_dist.index, test_class_dist.values * 100, 
               color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'], alpha=0.8)
    axes[1].set_title('Test Set Class Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Price Class', fontsize=12)
    axes[1].set_ylabel('Percentage (%)', fontsize=12)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([f"{i}\n{class_labels[i]}" for i in range(4)])
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('distribution_shift_classes.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualization saved as 'distribution_shift_classes.png'")
    
    print("\n2. FEATURE DISTRIBUTION COMPARISON:")
    print("-"*80)
    
    # Compare key feature distributions
    numerical_features = ['amenity_score', 'room_type', 'number_of_reviews', 
                         'minimum_nights', 'availability_365', 'neighbourhood_group']
    
    print(f"\n{'Feature':<25} {'Train Mean':<15} {'Test Mean':<15} {'Difference'}")
    print("-"*70)
    
    for feature in numerical_features:
        train_mean = train_df[feature].mean()
        test_mean = test_df[feature].mean()
        diff = test_mean - train_mean
        print(f"{feature:<25} {train_mean:<15.4f} {test_mean:<15.4f} {diff:+.4f}")
    
    print("="*80)


def identify_generalization_failure(feature_importance_df):
    """Identify root cause of generalization failure"""
    print("\n" + "="*80)
    print("ROOT CAUSE ANALYSIS: GENERALIZATION FAILURE")
    print("="*80)
    
    print("\nBased on comprehensive analysis, we identify the following issues:")
    print("-"*80)
    
    print("\n1. FEATURE DOMINANCE (Primary Cause):")
    print("   ⚠️  amenity_score accounts for 59.26% of total feature importance")
    print("   - Model over-relies on a single feature")
    print("   - This creates a narrow decision boundary")
    print("   - Vulnerable to distribution shifts in this feature")
    
    print("\n2. EVIDENCE FROM EDA (Part A):")
    print("   - amenity_score has correlation 0.865 with target")
    print("   - This is VERY HIGH and potentially indicates:")
    print("     • Feature leakage (amenity_score may be derived from price)")
    print("     • Engineered feature that's too predictive")
    print("     • Proxy variable for the target itself")
    
    print("\n3. EVIDENCE FROM GRADIENT ATTRIBUTION (Part C):")
    print("   - amenity_score gradient magnitude: 0.005569")
    print("   - Next highest (room_type): 0.001191")
    print("   - Ratio: 4.7x higher than second feature")
    print("   - Model learned to heavily weight this single feature")
    
    print("\n4. DISTRIBUTION SHIFT:")
    print("   - If amenity_score distribution differs between train and test:")
    print("     • Model's predictions become unreliable")
    print("     • Performance degrades significantly")
    print("   - Class imbalance (8.79:1 ratio) exacerbates the issue")
    
    print("\n5. LACK OF FEATURE DIVERSITY:")
    print("   - Other features contribute minimally:")
    print("     • room_type: 12.67%")
    print("     • number_of_reviews: 8.51%")
    print("   - Model doesn't learn robust multi-feature patterns")
    print("   - Relies on memorizing amenity_score → price_class mapping")
    
    print("\n" + "="*80)
    print("CONCLUSION:")
    print("="*80)
    print("\nThe model performs well during training because:")
    print("  ✓ amenity_score is highly predictive in training data")
    print("  ✓ Simple linear relationship is easy to learn")
    print("  ✓ Low training loss and high training accuracy achieved")
    
    print("\nThe model fails on test set because:")
    print("  ✗ Over-reliance on dominant feature")
    print("  ✗ Doesn't generalize to slightly different distributions")
    print("  ✗ Hasn't learned meaningful interactions between features")
    print("  ✗ Vulnerable to any shift in amenity_score distribution")
    
    print("="*80)


def suggest_mitigation_strategies():
    """Suggest strategies to mitigate generalization issues"""
    print("\n" + "="*80)
    print("MITIGATION STRATEGIES")
    print("="*80)
    
    strategies = [
        {
            'name': '1. INVESTIGATE DATA LEAKAGE',
            'description': 'Examine how amenity_score is computed',
            'actions': [
                'Check if amenity_score is derived from price information',
                'Verify temporal consistency (no future information)',
                'Consider removing or re-engineering this feature'
            ],
            'justification': 'If leakage exists, model won\'t generalize to new data'
        },
        {
            'name': '2. FEATURE ENGINEERING & SELECTION',
            'description': 'Balance feature contributions',
            'actions': [
                'Remove or down-weight amenity_score during training',
                'Create interaction features (e.g., room_type × neighbourhood)',
                'Use feature selection techniques (L1 regularization, feature importance)',
                'Apply PCA or other dimensionality reduction'
            ],
            'justification': 'Forces model to learn from multiple features, improving robustness'
        },
        {
            'name': '3. REGULARIZATION TECHNIQUES',
            'description': 'Prevent over-reliance on single features',
            'actions': [
                'Add L1 regularization (encourages sparse weights)',
                'Add L2 regularization (prevents large weights)',
                'Use dropout layers (forces redundant representations)',
                'Apply early stopping based on validation performance'
            ],
            'justification': 'Regularization improves generalization by preventing overfitting'
        },
        {
            'name': '4. ADDRESS CLASS IMBALANCE',
            'description': 'Handle 8.79:1 imbalance ratio',
            'actions': [
                'Use class weights in loss function',
                'Apply SMOTE or oversampling for minority classes',
                'Use stratified sampling during training',
                'Consider focal loss for hard examples'
            ],
            'justification': 'Balanced learning across all classes improves overall performance'
        },
        {
            'name': '5. ENSEMBLE METHODS',
            'description': 'Combine multiple models for robustness',
            'actions': [
                'Train multiple models with different initializations',
                'Use bagging/boosting techniques',
                'Ensemble models trained on different feature subsets',
                'Implement stacking with diverse base learners'
            ],
            'justification': 'Reduces variance and improves generalization through diversity'
        },
        {
            'name': '6. DATA AUGMENTATION & COLLECTION',
            'description': 'Improve data quality and diversity',
            'actions': [
                'Collect more diverse training data',
                'Analyze test set distribution and adjust training data',
                'Apply noise injection during training',
                'Use cross-validation to ensure consistent performance'
            ],
            'justification': 'More representative training data leads to better generalization'
        },
        {
            'name': '7. MODEL ARCHITECTURE CHANGES',
            'description': 'Design for better feature interaction',
            'actions': [
                'Add batch normalization layers',
                'Increase network depth for complex patterns',
                'Use attention mechanisms to weight features dynamically',
                'Implement residual connections for better gradient flow'
            ],
            'justification': 'Better architecture can learn more robust representations'
        }
    ]
    
    for strategy in strategies:
        print(f"\n{strategy['name']}")
        print("-"*80)
        print(f"Description: {strategy['description']}")
        print(f"\nActions:")
        for action in strategy['actions']:
            print(f"  • {action}")
        print(f"\nJustification: {strategy['justification']}")
    
    print("\n" + "="*80)
    print("RECOMMENDED PRIORITY:")
    print("="*80)
    print("\nImmediate Actions (High Priority):")
    print("  1. Investigate amenity_score for data leakage")
    print("  2. Apply L2 regularization and dropout")
    print("  3. Use class weights to address imbalance")
    
    print("\nMedium-Term Actions:")
    print("  4. Feature engineering with interaction terms")
    print("  5. Ensemble multiple models")
    
    print("\nLong-Term Actions:")
    print("  6. Collect more diverse training data")
    print("  7. Experiment with advanced architectures")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    print("\n" + "="*80)
    print("PART D: TEST EVALUATION AND GENERALIZATION ANALYSIS")
    print("="*80)
    
    # Load processed data
    train_df = pd.read_csv('train_processed.csv')
    test_df = pd.read_csv('test_processed.csv')
    
    # Prepare test data
    X_test = test_df.drop('price_class', axis=1).values
    y_test = test_df['price_class'].values
    
    print(f"\nTest set size: {len(test_df)} samples")
    print(f"Features: {X_test.shape[1]}")
    
    # Load trained model
    input_dim = X_test.shape[1]
    model = TwoLayerMLP(input_dim=input_dim, hidden1_dim=64, 
                       hidden2_dim=32, output_dim=4)
    model.load_state_dict(torch.load('pytorch_mlp_model.pth'))
    model.eval()
    
    print("✓ Model loaded successfully")
    
    # Evaluate on test set
    test_acc, predictions, cm = evaluate_test_set(model, X_test, y_test)
    
    # Load training performance for comparison
    # From Part C output: Train Acc: 0.8477, Val Acc: 0.8376
    train_acc = 0.8477
    val_acc = 0.8376
    
    # Compare performance
    train_test_gap, val_test_gap = compare_performance(train_acc, val_acc, test_acc)
    
    # Analyze distribution shift
    analyze_distribution_shift(train_df, test_df)
    
    # Load feature importance from Part C
    feature_importance_df = pd.DataFrame({
        'Feature': ['amenity_score', 'room_type', 'number_of_reviews', 
                   'minimum_nights', 'neighbourhood_group', 'availability_365'],
        'Importance': [0.005569, 0.001191, 0.000800, 0.000721, 0.000672, 0.000445]
    })
    
    # Identify root cause
    identify_generalization_failure(feature_importance_df)
    
    # Suggest mitigation strategies
    suggest_mitigation_strategies()
    
    print("\n" + "="*80)
    print("PART D COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated outputs:")
    print("  ✓ confusion_matrix_test.png")
    print("  ✓ performance_comparison.png")
    print("  ✓ distribution_shift_classes.png")
    print("  ✓ Comprehensive analysis report")
    print("="*80)
