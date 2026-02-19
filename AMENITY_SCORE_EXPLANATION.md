# Understanding amenity_score and Distribution Shift Detection

## 1. What Does amenity_score Represent?

### **Definition:**
`amenity_score` is a **numerical quality rating** for Airbnb listings, likely representing:
- **Composite amenity quality score** (0-100 scale)
- **Listing quality indicator** based on available amenities
- **Quality rating** derived from listing features

### **Observed Characteristics:**

**Value Range:**
- Minimum: 10.0
- Maximum: 99.0
- Mean (Training): 51.99
- Mean (Test): 54.15

**Distribution by Price Class:**
```
Budget (0):    Mean = 22.65, Range: 10-35
Moderate (1):  Mean = 46.94, Range: 28-68
Premium (2):   Mean = 70.76, Range: 55-88
Luxury (3):    Mean = 87.04, Range: 75-99
```

**Key Observation:**
- **Clear separation** between price classes
- Higher amenity_score → Higher price class
- **Correlation: 0.875** (extremely high!)

### **What This Means:**

```
amenity_score ≈ 20-30  → Budget listing
amenity_score ≈ 40-50  → Moderate listing
amenity_score ≈ 70-75  → Premium listing
amenity_score ≈ 85-95  → Luxury listing
```

**⚠️ Potential Issue:**
- Correlation of **0.875** suggests amenity_score might be:
  - **Derived from price** (data leakage)
  - **Too predictive** (makes other features irrelevant)
  - **Proxy variable** for price class itself

---

## 2. How to Check if Distribution is NOT Even (Distribution Shift)

### **Method 1: Visual Comparison**

#### **A. Histogram Comparison**
```python
plt.hist(train['amenity_score'], bins=50, alpha=0.7, label='Training')
plt.hist(test['amenity_score'], bins=50, alpha=0.7, label='Test')
```

**What to Look For:**
- **Different peaks** → Distributions differ
- **Shifted centers** → Means differ
- **Different spreads** → Variances differ

**Our Results:**
- Test distribution is **shifted to the right** (higher values)
- Test has **wider spread** (more variance)

#### **B. Box Plot Comparison**
```python
plt.boxplot([train['amenity_score'], test['amenity_score']])
```

**What to Look For:**
- **Different medians** → Central tendency differs
- **Different box positions** → Distributions shifted
- **Different whisker lengths** → Variances differ

**Our Results:**
- Test median is **higher** than training
- Test has **more outliers** (wider distribution)

#### **C. Kernel Density Estimation (KDE)**
```python
train['amenity_score'].plot(kind='kde', label='Training')
test['amenity_score'].plot(kind='kde', label='Test')
```

**What to Look For:**
- **Overlapping curves** → Similar distributions
- **Separated curves** → Different distributions
- **Different shapes** → Different underlying patterns

**Our Results:**
- Curves are **shifted** and have **different shapes**
- Clear evidence of distribution difference

### **Method 2: Statistical Tests**

#### **A. Kolmogorov-Smirnov Test**
**Purpose:** Tests if two samples come from the same distribution

```python
from scipy.stats import ks_2samp
statistic, pvalue = ks_2samp(train['amenity_score'], test['amenity_score'])
```

**Interpretation:**
- **p-value < 0.05** → Distributions are **significantly different**
- **p-value >= 0.05** → Distributions are **similar**

**Our Results:**
- **Statistic: 0.135**
- **P-value: 0.000** (< 0.05)
- **Conclusion: DISTRIBUTIONS ARE DIFFERENT** ✓

#### **B. Independent T-Test**
**Purpose:** Tests if two samples have the same mean

```python
from scipy.stats import ttest_ind
statistic, pvalue = ttest_ind(train['amenity_score'], test['amenity_score'])
```

**Interpretation:**
- **p-value < 0.05** → Means are **significantly different**
- **p-value >= 0.05** → Means are **similar**

**Our Results:**
- **T-statistic: -8.28**
- **P-value: 0.000** (< 0.05)
- **Train mean: 51.99**
- **Test mean: 54.15**
- **Difference: +2.16**
- **Conclusion: MEANS ARE DIFFERENT** ✓

#### **C. Levene's Test**
**Purpose:** Tests if two samples have the same variance

```python
from scipy.stats import levene
statistic, pvalue = levene(train['amenity_score'], test['amenity_score'])
```

**Interpretation:**
- **p-value < 0.05** → Variances are **significantly different**
- **p-value >= 0.05** → Variances are **similar**

**Our Results:**
- **Statistic: 2045.64**
- **P-value: 0.000** (< 0.05)
- **Train std: 19.46**
- **Test std: 25.85**
- **Difference: +6.39**
- **Conclusion: VARIANCES ARE DIFFERENT** ✓

### **Method 3: After Normalization Check**

**Purpose:** Check if distributions differ even after normalization

**Process:**
1. Fit scaler on **training data only**
2. Transform **both** train and test with same scaler
3. Check if test statistics are still different

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(train[['amenity_score']])  # Fit on training

train_normalized = scaler.transform(train[['amenity_score']])
test_normalized = scaler.transform(test[['amenity_score']])

# Check statistics
print(f"Train mean: {train_normalized.mean():.6f}")  # Should be ~0
print(f"Test mean:  {test_normalized.mean():.6f}")   # Should be ~0 if distributions match
```

**What to Look For:**
- **Train mean ≈ 0, std ≈ 1** → Normalization worked
- **Test mean ≈ 0** → Distributions match (good!)
- **Test mean ≠ 0** → Distributions differ (bad!)

**Our Results:**
- **Train mean: 0.000000** ✓ (normalized correctly)
- **Train std: 1.000000** ✓ (normalized correctly)
- **Test mean: 0.111239** ✗ (NOT zero!)
- **Test std: 1.328094** ✗ (NOT one!)

**Conclusion:**
- Even after normalization, test set is **shifted**
- Test values are **systematically higher**
- This confirms **distribution shift**

---

## 3. Summary of Evidence

### **Distribution Shift Detected: ✓**

| Test | Result | Evidence |
|------|--------|----------|
| **Kolmogorov-Smirnov** | p < 0.05 | Distributions differ |
| **T-Test** | p < 0.05 | Means differ (+2.16) |
| **Levene's Test** | p < 0.05 | Variances differ (+6.39) |
| **After Normalization** | Mean ≠ 0 | Shift remains (+0.11) |

### **What This Means:**

1. **Test set has systematically higher amenity_score values**
   - Mean difference: +2.16 points
   - More variance: +6.39 std units

2. **Even after normalization, shift persists**
   - Normalized test mean: 0.11 (should be 0.0)
   - Indicates fundamental distribution difference

3. **Model's learned thresholds won't match test data**
   - Model learned: "if normalized_score ≈ 0.0 → Moderate"
   - Test data: normalized_score ≈ 0.11
   - Result: Wrong predictions

---

## 4. Why This Causes Poor Test Performance

### **The Problem:**

```
Training Distribution:
  amenity_score: Mean=51.99, Std=19.46
  Normalized: Mean=0.00, Std=1.00
  
Test Distribution:
  amenity_score: Mean=54.15, Std=25.85
  Normalized: Mean=0.11, Std=1.33  ← SHIFTED!
```

### **Model's Learned Mapping:**

```
Normalized amenity_score → Price Class
  0.0 → Moderate (1)
  1.0 → Premium (2)
  2.0 → Luxury (3)
```

### **What Happens on Test Set:**

```
Test normalized values: 0.11, 1.11, 2.11, ...
Model expects:           0.00, 1.00, 2.00, ...
Result: Thresholds don't match → Wrong predictions
```

### **Impact:**

- **Model relies 59.26% on amenity_score**
- **Learned thresholds based on training distribution**
- **Test distribution is shifted**
- **Result: 34.49% test accuracy** (vs 84.77% training)

---

## 5. How to Check Distribution Shift (Step-by-Step Guide)

### **Quick Check:**

```python
import pandas as pd
from scipy.stats import ks_2samp, ttest_ind

# Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 1. Compare means
print(f"Train mean: {train['amenity_score'].mean():.2f}")
print(f"Test mean:  {test['amenity_score'].mean():.2f}")
print(f"Difference: {test['amenity_score'].mean() - train['amenity_score'].mean():.2f}")

# 2. Statistical test
stat, pval = ks_2samp(train['amenity_score'].dropna(), 
                      test['amenity_score'].dropna())
print(f"\nKolmogorov-Smirnov test:")
print(f"  P-value: {pval:.6f}")
if pval < 0.05:
    print("  ⚠️  Distributions are DIFFERENT")
else:
    print("  ✓ Distributions are similar")
```

### **Comprehensive Check:**

1. **Visual inspection** (histograms, box plots, KDE)
2. **Statistical tests** (KS test, t-test, Levene's test)
3. **After normalization check** (normalize and compare means)

### **Red Flags:**

- ✅ **Mean difference > 1%** → Potential shift
- ✅ **P-value < 0.05** → Significant difference
- ✅ **Normalized mean ≠ 0** → Shift persists
- ✅ **Different variance** → Distribution shape differs

---

## Conclusion

**amenity_score** is a quality rating that:
- Strongly predicts price class (correlation 0.875)
- Has clear separation between classes
- May suffer from data leakage

**Distribution shift** is confirmed by:
- Statistical tests (all p < 0.05)
- Visual inspection (shifted distributions)
- After normalization check (mean ≠ 0)

**This explains** why the model fails on test set:
- Over-reliance on amenity_score (59.26%)
- Learned thresholds don't match test distribution
- Poor generalization (34.49% accuracy)
