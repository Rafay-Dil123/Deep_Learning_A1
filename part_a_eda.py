"""
Part A: Exploratory Data Analysis (EDA)
Deep Learning Assignment 1
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

class AirbnbEDA:
    """
    Comprehensive EDA class for Airbnb dataset
    """
    
    def __init__(self, train_path='train.csv', test_path='test.csv'):
        """Initialize and load datasets"""
        self.train_df = pd.read_csv(train_path)
        self.test_df = pd.read_csv(test_path)
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def describe_structure(self):
        """1. Describe dataset structure"""
        print("="*80)
        print("DATASET STRUCTURE ANALYSIS")
        print("="*80)
        print(f"\nTraining Set:")
        print(f"  - Number of samples: {len(self.train_df)}")
        print(f"  - Number of features: {len(self.train_df.columns) - 1}")  # Excluding target
        print(f"  - Total columns: {len(self.train_df.columns)}")
        
        print(f"\nTest Set:")
        print(f"  - Number of samples: {len(self.test_df)}")
        print(f"  - Number of features: {len(self.test_df.columns) - 1}")
        
        print(f"\nColumn Information:")
        print(f"{'Feature':<25} {'Type':<20} {'Unique Values':<15} {'Category'}")
        print("-"*80)
        
        for col in self.train_df.columns:
            dtype = str(self.train_df[col].dtype)
            unique = self.train_df[col].nunique()
            
            if col == 'price_class':
                category = 'Target Variable'
            elif dtype == 'object':
                category = 'Categorical'
            else:
                category = 'Numerical'
            
            print(f"{col:<25} {dtype:<20} {unique:<15} {category}")
        
        print(f"\nData Types Summary:")
        print(self.train_df.dtypes.value_counts())
        
        # Display first few rows
        print(f"\nFirst 5 rows of training data:")
        print(self.train_df.head())
        
        return {
            'train_samples': len(self.train_df),
            'test_samples': len(self.test_df),
            'num_features': len(self.train_df.columns) - 1,
            'columns': self.train_df.columns.tolist()
        }
    
    def analyze_missing_values(self):
        """2. Identify and handle missing values"""
        print("\n" + "="*80)
        print("MISSING VALUES ANALYSIS")
        print("="*80)
        
        # Training set
        print("\nTraining Set Missing Values:")
        train_missing = self.train_df.isnull().sum()
        train_missing_pct = (train_missing / len(self.train_df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Count': train_missing,
            'Percentage': train_missing_pct
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        
        if len(missing_df) > 0:
            print(missing_df)
        else:
            print("No missing values found!")
        
        # Test set
        print("\nTest Set Missing Values:")
        test_missing = self.test_df.isnull().sum()
        test_missing_pct = (test_missing / len(self.test_df)) * 100
        
        test_missing_df = pd.DataFrame({
            'Missing Count': test_missing,
            'Percentage': test_missing_pct
        })
        test_missing_df = test_missing_df[test_missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        
        if len(test_missing_df) > 0:
            print(test_missing_df)
        else:
            print("No missing values found!")
        
        # Strategy for handling missing values
        print("\n" + "-"*80)
        print("MISSING VALUE HANDLING STRATEGY:")
        print("-"*80)
        
        strategies = []
        
        for col in self.train_df.columns:
            if self.train_df[col].isnull().sum() > 0:
                if self.train_df[col].dtype == 'object':
                    strategy = f"Mode imputation (most frequent value)"
                    self.train_df[col].fillna(self.train_df[col].mode()[0], inplace=True)
                    self.test_df[col].fillna(self.train_df[col].mode()[0], inplace=True)
                else:
                    strategy = f"Median imputation (robust to outliers)"
                    self.train_df[col].fillna(self.train_df[col].median(), inplace=True)
                    self.test_df[col].fillna(self.train_df[col].median(), inplace=True)
                
                strategies.append({
                    'Feature': col,
                    'Type': self.train_df[col].dtype,
                    'Strategy': strategy
                })
        
        if strategies:
            for s in strategies:
                print(f"\n{s['Feature']}:")
                print(f"  Type: {s['Type']}")
                print(f"  Strategy: {s['Strategy']}")
                print(f"  Justification: ", end="")
                if 'Median' in s['Strategy']:
                    print("Median is robust to outliers and preserves the central tendency without being affected by extreme values.")
                else:
                    print("Mode preserves the most common category, maintaining the distribution of categorical data.")
        
        # Verify no missing values remain
        print(f"\n\nVerification:")
        print(f"Training set - Remaining missing values: {self.train_df.isnull().sum().sum()}")
        print(f"Test set - Remaining missing values: {self.test_df.isnull().sum().sum()}")
        
        return missing_df, strategies
    
    def analyze_class_distribution(self):
        """3. Analyze target variable distribution"""
        print("\n" + "="*80)
        print("CLASS DISTRIBUTION ANALYSIS")
        print("="*80)
        
        # Get class distribution
        class_counts = self.train_df['price_class'].value_counts().sort_index()
        class_pct = (class_counts / len(self.train_df)) * 100
        
        print("\nClass Distribution:")
        print(f"{'Class':<15} {'Label':<15} {'Count':<10} {'Percentage'}")
        print("-"*60)
        
        class_labels = {0: 'Budget', 1: 'Moderate', 2: 'Premium', 3: 'Luxury'}
        for cls, count in class_counts.items():
            pct = class_pct[cls]
            print(f"{cls:<15} {class_labels[cls]:<15} {count:<10} {pct:.2f}%")
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Bar chart
        bars = axes[0].bar(class_counts.index, class_counts.values, 
                          color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
        axes[0].set_xlabel('Price Class', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[0].set_title('Distribution of Price Classes', fontsize=14, fontweight='bold')
        axes[0].set_xticks(class_counts.index)
        axes[0].set_xticklabels([f"{i}\n{class_labels[i]}" for i in class_counts.index])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
        axes[1].pie(class_counts.values, labels=[class_labels[i] for i in class_counts.index],
                   autopct='%1.1f%%', colors=colors, startangle=90)
        axes[1].set_title('Price Class Distribution (Percentage)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved as 'class_distribution.png'")
        
        # Analyze imbalance
        print("\n" + "-"*60)
        print("IMBALANCE ANALYSIS:")
        max_class = class_counts.max()
        min_class = class_counts.min()
        imbalance_ratio = max_class / min_class
        
        print(f"Most frequent class: {class_counts.idxmax()} ({class_labels[class_counts.idxmax()]}) - {max_class} samples")
        print(f"Least frequent class: {class_counts.idxmin()} ({class_labels[class_counts.idxmin()]}) - {min_class} samples")
        print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        if imbalance_ratio > 3:
            print("\n⚠️  SIGNIFICANT CLASS IMBALANCE DETECTED!")
            print("This imbalance may cause the model to be biased towards the majority class.")
            print("Recommended strategies: class weighting, oversampling minority classes, or SMOTE.")
        elif imbalance_ratio > 1.5:
            print("\n⚠️  MODERATE CLASS IMBALANCE detected.")
            print("Consider using class weights during training.")
        else:
            print("\n✓ Classes are relatively balanced.")
        
        return class_counts
    
    def encode_categorical_features(self):
        """4. Encode categorical variables"""
        print("\n" + "="*80)
        print("CATEGORICAL VARIABLE ENCODING")
        print("="*80)
        
        # Identify categorical columns
        categorical_cols = self.train_df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"\nCategorical features identified: {categorical_cols}")
        
        for col in categorical_cols:
            print(f"\n{col}:")
            print(f"  Unique values: {self.train_df[col].nunique()}")
            print(f"  Values: {self.train_df[col].unique()}")
        
        print("\n" + "-"*80)
        print("ENCODING STRATEGY:")
        print("-"*80)
        print("\nMethod: Label Encoding")
        print("\nJustification:")
        print("- Label encoding is chosen because:")
        print("  1. Tree-based models and neural networks can learn from ordinal relationships")
        print("  2. Reduces dimensionality compared to one-hot encoding")
        print("  3. Efficient for features with multiple categories")
        print("  4. Preserves memory and computational efficiency")
        print("\nNote: While one-hot encoding avoids imposing ordinal relationships,")
        print("      for neural networks, label encoding often works well as the network")
        print("      learns appropriate representations through its hidden layers.")
        
        # Apply label encoding
        print("\n" + "-"*80)
        print("APPLYING LABEL ENCODING:")
        print("-"*80)
        
        for col in categorical_cols:
            le = LabelEncoder()
            self.train_df[col] = le.fit_transform(self.train_df[col])
            self.test_df[col] = le.transform(self.test_df[col])
            self.label_encoders[col] = le
            
            print(f"\n{col}:")
            print(f"  Original → Encoded")
            for i, label in enumerate(le.classes_):
                print(f"  {label} → {i}")
        
        print("\n✓ Categorical encoding completed!")
        
        return self.label_encoders
    
    def normalize_features(self):
        """5. Normalize numerical features"""
        print("\n" + "="*80)
        print("FEATURE NORMALIZATION")
        print("="*80)
        
        # Identify numerical features (excluding target)
        numerical_cols = self.train_df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols.remove('price_class')  # Remove target variable
        
        print(f"\nNumerical features to normalize: {numerical_cols}")
        
        print("\n" + "-"*80)
        print("NORMALIZATION METHOD: StandardScaler (Z-score normalization)")
        print("-"*80)
        
        print("\nFormula: z = (x - μ) / σ")
        print("where:")
        print("  x = original value")
        print("  μ = mean of the feature")
        print("  σ = standard deviation of the feature")
        
        print("\nJustification:")
        print("- StandardScaler is chosen because:")
        print("  1. Centers data around 0 with unit variance")
        print("  2. Works well with gradient descent optimization")
        print("  3. Preserves the shape of the original distribution")
        print("  4. Handles outliers better than min-max scaling")
        print("  5. Essential for neural networks to ensure stable gradient flow")
        print("  6. Features with different scales can dominate the loss function")
        
        # Display statistics before normalization
        print("\n" + "-"*80)
        print("STATISTICS BEFORE NORMALIZATION:")
        print("-"*80)
        print(self.train_df[numerical_cols].describe())
        
        # Apply normalization
        self.train_df[numerical_cols] = self.scaler.fit_transform(self.train_df[numerical_cols])
        self.test_df[numerical_cols] = self.scaler.transform(self.test_df[numerical_cols])
        
        print("\n" + "-"*80)
        print("STATISTICS AFTER NORMALIZATION:")
        print("-"*80)
        print(self.train_df[numerical_cols].describe())
        
        print("\n✓ Feature normalization completed!")
        print("Note: Mean ≈ 0 and Std ≈ 1 for all features")
        
        return self.scaler
    
    def analyze_feature_relationships(self):
        """6. Analyze relationships between features and target"""
        print("\n" + "="*80)
        print("FEATURE-TARGET RELATIONSHIP ANALYSIS")
        print("="*80)
        
        numerical_cols = self.train_df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols.remove('price_class')
        
        # Create visualizations
        n_features = len(numerical_cols)
        n_rows = (n_features + 2) // 3
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5*n_rows))
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for idx, col in enumerate(numerical_cols):
            ax = axes[idx]
            
            # Box plot for each feature vs price class
            self.train_df.boxplot(column=col, by='price_class', ax=ax)
            ax.set_title(f'{col} vs Price Class', fontweight='bold')
            ax.set_xlabel('Price Class')
            ax.set_ylabel(col)
            plt.sca(ax)
            plt.xticks([1, 2, 3, 4], ['Budget', 'Moderate', 'Premium', 'Luxury'])
        
        # Remove empty subplots
        for idx in range(n_features, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig('feature_target_relationships.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved as 'feature_target_relationships.png'")
        
        # Statistical analysis
        print("\n" + "-"*80)
        print("STATISTICAL CORRELATION WITH TARGET:")
        print("-"*80)
        
        correlations = []
        for col in numerical_cols:
            corr = self.train_df[col].corr(self.train_df['price_class'])
            correlations.append((col, corr))
        
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)
        
        print(f"\n{'Feature':<25} {'Correlation':<15} {'Strength'}")
        print("-"*60)
        for feat, corr in correlations:
            if abs(corr) > 0.5:
                strength = "Strong"
            elif abs(corr) > 0.3:
                strength = "Moderate"
            elif abs(corr) > 0.1:
                strength = "Weak"
            else:
                strength = "Very Weak"
            
            print(f"{feat:<25} {corr:>+.4f}          {strength}")
        
        return correlations
    
    def visualize_correlation_matrix(self):
        """7. Visualize correlation matrix"""
        print("\n" + "="*80)
        print("CORRELATION MATRIX ANALYSIS")
        print("="*80)
        
        numerical_cols = self.train_df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Compute correlation matrix
        corr_matrix = self.train_df[numerical_cols].corr()
        
        # Visualize
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.3f', 
                   cmap='coolwarm', center=0, square=True,
                   linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix of Numerical Features', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved as 'correlation_matrix.png'")
        
        # Identify highly correlated pairs
        print("\n" + "-"*80)
        print("HIGHLY CORRELATED FEATURE PAIRS:")
        print("-"*80)
        
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.7:
                    high_corr_pairs.append((
                        corr_matrix.columns[i],
                        corr_matrix.columns[j],
                        corr_matrix.iloc[i, j]
                    ))
        
        if high_corr_pairs:
            print(f"\n{'Feature 1':<25} {'Feature 2':<25} {'Correlation'}")
            print("-"*70)
            for feat1, feat2, corr in high_corr_pairs:
                print(f"{feat1:<25} {feat2:<25} {corr:>+.4f}")
            
            print("\n⚠️  High correlation detected!")
            print("This indicates potential multicollinearity.")
            print("Consider feature selection or dimensionality reduction.")
        else:
            print("\n✓ No highly correlated pairs found (threshold: |r| > 0.7)")
            print("Features are relatively independent.")
        
        return corr_matrix, high_corr_pairs
    
    def feature_importance_prediction(self):
        """8. Predict most influential features"""
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE PREDICTION")
        print("="*80)
        
        numerical_cols = self.train_df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols.remove('price_class')
        
        # Compute correlations with target
        correlations = []
        for col in numerical_cols:
            corr = abs(self.train_df[col].corr(self.train_df['price_class']))
            correlations.append((col, corr))
        
        correlations.sort(key=lambda x: x[1], reverse=True)
        
        print("\nRANKED FEATURE IMPORTANCE (Based on correlation with target):")
        print("-"*80)
        print(f"{'Rank':<6} {'Feature':<25} {'|Correlation|':<15} {'Prediction'}")
        print("-"*80)
        
        for rank, (feat, corr) in enumerate(correlations, 1):
            if rank <= 3:
                prediction = "Highly Influential ⭐"
            elif rank <= 5:
                prediction = "Moderately Influential"
            else:
                prediction = "Less Influential"
            
            print(f"{rank:<6} {feat:<25} {corr:.4f}          {prediction}")
        
        print("\n" + "-"*80)
        print("ANALYSIS AND EXPECTATIONS:")
        print("-"*80)
        
        top_features = [f[0] for f in correlations[:3]]
        print(f"\nMost influential features expected: {', '.join(top_features)}")
        
        print("\nReasons:")
        for feat, corr in correlations[:3]:
            print(f"  • {feat}: Shows strong correlation ({corr:.3f}) with price class")
        
        # Check for suspiciously dominant features
        print("\n" + "-"*80)
        print("CHECKING FOR SUSPICIOUS PATTERNS:")
        print("-"*80)
        
        if correlations[0][1] > 0.9:
            print(f"\n⚠️  WARNING: {correlations[0][0]} shows VERY HIGH correlation ({correlations[0][1]:.3f})")
            print("This feature may be:")
            print("  - Data leakage (feature derived from target)")
            print("  - Suspiciously dominant")
            print("  - A proxy for the target variable")
            print("\nRecommendation: Investigate this feature carefully!")
        else:
            print("\n✓ No suspiciously dominant features detected.")
            print("All correlations are within reasonable ranges.")
        
        return correlations
    
    def run_complete_eda(self):
        """Run complete EDA pipeline"""
        print("\n" + "="*80)
        print("COMPLETE EXPLORATORY DATA ANALYSIS")
        print("DEEP LEARNING ASSIGNMENT 1 - PART A")
        print("="*80)
        
        # 1. Dataset structure
        structure = self.describe_structure()
        
        # 2. Missing values
        missing_info, strategies = self.analyze_missing_values()
        
        # 3. Class distribution
        class_dist = self.analyze_class_distribution()
        
        # 4. Encode categorical
        encoders = self.encode_categorical_features()
        
        # 5. Normalize features
        scaler = self.normalize_features()
        
        # 6. Feature relationships
        correlations = self.analyze_feature_relationships()
        
        # 7. Correlation matrix
        corr_matrix, high_corr = self.visualize_correlation_matrix()
        
        # 8. Feature importance prediction
        importance = self.feature_importance_prediction()
        
        print("\n" + "="*80)
        print("EDA COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nGenerated outputs:")
        print("  ✓ class_distribution.png")
        print("  ✓ feature_target_relationships.png")
        print("  ✓ correlation_matrix.png")
        print("  ✓ Processed train and test datasets")
        
        # Save processed data
        self.train_df.to_csv('train_processed.csv', index=False)
        self.test_df.to_csv('test_processed.csv', index=False)
        print("\n  ✓ train_processed.csv")
        print("  ✓ test_processed.csv")
        
        return {
            'structure': structure,
            'missing_info': missing_info,
            'class_dist': class_dist,
            'encoders': encoders,
            'scaler': scaler,
            'correlations': correlations,
            'corr_matrix': corr_matrix,
            'importance': importance
        }

if __name__ == "__main__":
    # Run complete EDA with fixed normalization
    eda = AirbnbEDA('train.csv', 'test.csv')
    results = eda.run_complete_eda()
    
    print("\n" + "="*80)
    print("All EDA results have been computed and saved!")
    print("Test set is now correctly normalized using training scaler.")
    print("="*80)
