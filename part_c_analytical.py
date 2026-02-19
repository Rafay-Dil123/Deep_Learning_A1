"""
Part C(a): Analytical Derivation of Gradient-Based Feature Attribution
Deep Learning Assignment 1

This file contains LaTeX formatted analytical derivations.
"""

latex_derivation = r"""
\documentclass[12pt]{article}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{algorithm}
\usepackage{algorithmic}
\usepackage{geometry}
\geometry{margin=1in}

\title{Part C(a): Gradient-Based Feature Attribution\\Analytical Derivation}
\author{Deep Learning Assignment 1}
\date{}

\begin{document}

\maketitle

\section{Problem Statement}

We are required to analytically derive the gradient of the loss function with respect to each input feature, i.e., $\frac{\partial L}{\partial x}$, for a two-hidden-layer feedforward neural network. This gradient can be used for feature attribution to identify which input features most strongly influence the model's predictions.

\section{Network Architecture}

Consider a feedforward neural network with:
\begin{itemize}
    \item Input layer: $\mathbf{x} \in \mathbb{R}^d$ (input feature vector)
    \item First hidden layer: $\mathbf{h}_1 \in \mathbb{R}^{m_1}$ with weights $\mathbf{W}_1 \in \mathbb{R}^{d \times m_1}$ and bias $\mathbf{b}_1 \in \mathbb{R}^{m_1}$
    \item Second hidden layer: $\mathbf{h}_2 \in \mathbb{R}^{m_2}$ with weights $\mathbf{W}_2 \in \mathbb{R}^{m_1 \times m_2}$ and bias $\mathbf{b}_2 \in \mathbb{R}^{m_2}$
    \item Output layer: $\hat{\mathbf{y}} \in \mathbb{R}^k$ with weights $\mathbf{W}_3 \in \mathbb{R}^{m_2 \times k}$ and bias $\mathbf{b}_3 \in \mathbb{R}^k$
\end{itemize}

\section{Forward Propagation}

The forward pass is defined as:

\begin{align}
    \mathbf{z}_1 &= \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1 \\
    \mathbf{h}_1 &= g(\mathbf{z}_1) \\
    \mathbf{z}_2 &= \mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2 \\
    \mathbf{h}_2 &= g(\mathbf{z}_2) \\
    \mathbf{z}_3 &= \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3 \\
    \hat{\mathbf{y}} &= \text{softmax}(\mathbf{z}_3) \\
    L &= \ell(\hat{\mathbf{y}}, \mathbf{y})
\end{align}

where:
\begin{itemize}
    \item $\mathbf{x} \in \mathbb{R}^d$ is the input feature vector (column vector)
    \item $\mathbf{W}_1 \in \mathbb{R}^{m_1 \times d}$ is the weight matrix for first hidden layer
    \item $\mathbf{W}_2 \in \mathbb{R}^{m_2 \times m_1}$ is the weight matrix for second hidden layer
    \item $\mathbf{W}_3 \in \mathbb{R}^{k \times m_2}$ is the weight matrix for output layer
    \item $g(\cdot)$ is the activation function (sigmoid or ReLU), applied element-wise
    \item $\ell(\cdot, \cdot)$ is the cross-entropy loss function
\end{itemize}

\section{Derivation of $\frac{\partial L}{\partial \mathbf{x}}$}

To compute the gradient with respect to the input, we apply the chain rule step by step, working backwards from the loss.

\subsection{Step 1: Gradient at Output Layer}

For cross-entropy loss with softmax activation:

\begin{equation}
    \frac{\partial L}{\partial \mathbf{z}_3} = \hat{\mathbf{y}} - \mathbf{y}
\end{equation}

Let $\boldsymbol{\delta}_3 = \frac{\partial L}{\partial \mathbf{z}_3}$.

\subsection{Step 2: Gradient at Second Hidden Layer}

Using the chain rule:

\begin{align}
    \frac{\partial L}{\partial \mathbf{h}_2} &= \frac{\partial L}{\partial \mathbf{z}_3} \cdot \frac{\partial \mathbf{z}_3}{\partial \mathbf{h}_2} \\
    &= \mathbf{W}_3^T \boldsymbol{\delta}_3
\end{align}

Note: Since $\mathbf{z}_3 = \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3$, we have $\frac{\partial \mathbf{z}_3}{\partial \mathbf{h}_2} = \mathbf{W}_3^T$.

To propagate through the activation:

\begin{align}
    \frac{\partial L}{\partial \mathbf{z}_2} &= \frac{\partial L}{\partial \mathbf{h}_2} \odot g'(\mathbf{z}_2) \\
    &= \left( \mathbf{W}_3^T \boldsymbol{\delta}_3 \right) \odot g'(\mathbf{z}_2)
\end{align}

where $\odot$ denotes element-wise multiplication, and $g'(\cdot)$ is the derivative of the activation function.

Let $\boldsymbol{\delta}_2 = \frac{\partial L}{\partial \mathbf{z}_2}$.

\subsection{Step 3: Gradient at First Hidden Layer}

Similarly:

\begin{align}
    \frac{\partial L}{\partial \mathbf{h}_1} &= \frac{\partial L}{\partial \mathbf{z}_2} \cdot \frac{\partial \mathbf{z}_2}{\partial \mathbf{h}_1} \\
    &= \mathbf{W}_2^T \boldsymbol{\delta}_2
\end{align}

Since $\mathbf{z}_2 = \mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2$, we have $\frac{\partial \mathbf{z}_2}{\partial \mathbf{h}_1} = \mathbf{W}_2^T$.

Propagate through the activation:

\begin{align}
    \frac{\partial L}{\partial \mathbf{z}_1} &= \frac{\partial L}{\partial \mathbf{h}_1} \odot g'(\mathbf{z}_1) \\
    &= \left( \mathbf{W}_2^T \boldsymbol{\delta}_2 \right) \odot g'(\mathbf{z}_1)
\end{align}

Let $\boldsymbol{\delta}_1 = \frac{\partial L}{\partial \mathbf{z}_1}$.

\subsection{Step 4: Gradient with Respect to Input}

Finally, we compute the gradient with respect to the input features:

\begin{align}
    \frac{\partial L}{\partial \mathbf{x}} &= \frac{\partial L}{\partial \mathbf{z}_1} \cdot \frac{\partial \mathbf{z}_1}{\partial \mathbf{x}} \\
    &= \mathbf{W}_1^T \boldsymbol{\delta}_1
\end{align}

Since $\mathbf{z}_1 = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1$, we have $\frac{\partial \mathbf{z}_1}{\partial \mathbf{x}} = \mathbf{W}_1^T$.

\subsection{Complete Expression}

Combining all steps, the gradient with respect to input features is:

\begin{equation}
    \boxed{\frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}_1^T \left( g'(\mathbf{z}_1) \odot \left( \mathbf{W}_2^T \left( g'(\mathbf{z}_2) \odot \left( \mathbf{W}_3^T (\hat{\mathbf{y}} - \mathbf{y}) \right) \right) \right) \right)}
\end{equation}

This can be written step-by-step as:

\begin{align}
    \boldsymbol{\delta}_3 &= \hat{\mathbf{y}} - \mathbf{y} \\
    \boldsymbol{\delta}_2 &= g'(\mathbf{z}_2) \odot (\mathbf{W}_3^T \boldsymbol{\delta}_3) \\
    \boldsymbol{\delta}_1 &= g'(\mathbf{z}_1) \odot (\mathbf{W}_2^T \boldsymbol{\delta}_2) \\
    \frac{\partial L}{\partial \mathbf{x}} &= \mathbf{W}_1^T \boldsymbol{\delta}_1
\end{align}

where $\odot$ denotes element-wise multiplication (Hadamard product).

For individual input features $x_i$:

\begin{equation}
    \boxed{\frac{\partial L}{\partial x_i} = \left(\frac{\partial L}{\partial \mathbf{x}}\right)_i}
\end{equation}

\section{Pseudocode for Computing Input Gradients}

\begin{algorithm}
\caption{Gradient-Based Feature Attribution}
\begin{algorithmic}[1]
\REQUIRE Input $\mathbf{x}$, true label $\mathbf{y}$, trained network parameters $\{\mathbf{W}_1, \mathbf{b}_1, \mathbf{W}_2, \mathbf{b}_2, \mathbf{W}_3, \mathbf{b}_3\}$
\ENSURE Gradient vector $\frac{\partial L}{\partial \mathbf{x}}$, feature importance scores

\STATE \textbf{// Forward Pass}
\STATE $\mathbf{z}_1 \leftarrow \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1$
\STATE $\mathbf{h}_1 \leftarrow g(\mathbf{z}_1)$
\STATE $\mathbf{z}_2 \leftarrow \mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2$
\STATE $\mathbf{h}_2 \leftarrow g(\mathbf{z}_2)$
\STATE $\mathbf{z}_3 \leftarrow \mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3$
\STATE $\hat{\mathbf{y}} \leftarrow \text{softmax}(\mathbf{z}_3)$
\STATE $L \leftarrow \ell(\hat{\mathbf{y}}, \mathbf{y})$

\STATE
\STATE \textbf{// Backward Pass (Computing Input Gradients)}
\STATE $\boldsymbol{\delta}_3 \leftarrow \hat{\mathbf{y}} - \mathbf{y}$ \hfill $\triangleright$ Gradient at output layer
\STATE $\boldsymbol{\delta}_2 \leftarrow g'(\mathbf{z}_2) \odot (\mathbf{W}_3^T \boldsymbol{\delta}_3)$ \hfill $\triangleright$ Gradient at hidden layer 2
\STATE $\boldsymbol{\delta}_1 \leftarrow g'(\mathbf{z}_1) \odot (\mathbf{W}_2^T \boldsymbol{\delta}_2)$ \hfill $\triangleright$ Gradient at hidden layer 1
\STATE $\frac{\partial L}{\partial \mathbf{x}} \leftarrow \mathbf{W}_1^T \boldsymbol{\delta}_1$ \hfill $\triangleright$ Gradient w.r.t. input

\STATE
\STATE \textbf{// Compute Feature Attribution Scores}
\FOR{each training sample $i = 1$ to $N$}
    \STATE Compute $\frac{\partial L}{\partial \mathbf{x}^{(i)}}$ using above steps
    \STATE Store gradient: $\mathbf{G}^{(i)} \leftarrow \frac{\partial L}{\partial \mathbf{x}^{(i)}}$
\ENDFOR

\STATE
\STATE \textbf{// Average Magnitude Across All Samples}
\FOR{each feature $j = 1$ to $d$}
    \STATE $\text{importance}_j \leftarrow \frac{1}{N} \sum_{i=1}^{N} \left| G_j^{(i)} \right|$ \hfill $\triangleright$ Average absolute gradient
\ENDFOR

\STATE
\STATE \textbf{// Rank Features by Importance}
\STATE $\text{ranked\_features} \leftarrow \text{argsort}(\text{importance}, \text{descending})$

\RETURN $\frac{\partial L}{\partial \mathbf{x}}$, importance, ranked\_features
\end{algorithmic}
\end{algorithm}

\section{Using Average Magnitude for Feature Ranking}

The average magnitude of $\frac{\partial L}{\partial x_i}$ across all training samples provides a measure of feature importance:

\begin{equation}
    \text{Importance}(x_i) = \frac{1}{N} \sum_{n=1}^{N} \left| \frac{\partial L^{(n)}}{\partial x_i} \right|
\end{equation}

Features with higher average gradient magnitudes have a stronger influence on the loss function and therefore on the model's predictions.

\section{Justification from Optimization Perspective}

The magnitude of $\frac{\partial L}{\partial x_i}$ is a meaningful measure of feature contribution for the following reasons:

\begin{enumerate}
    \item \textbf{Sensitivity Analysis}: The gradient measures how sensitive the loss is to small changes in the input feature. A large gradient magnitude indicates that small perturbations in $x_i$ lead to large changes in the loss, signifying high importance.
    
    \item \textbf{First-Order Approximation}: By Taylor expansion, the change in loss due to a small change $\Delta x_i$ is approximately:
    \begin{equation}
        \Delta L \approx \frac{\partial L}{\partial x_i} \Delta x_i
    \end{equation}
    Thus, $\left|\frac{\partial L}{\partial x_i}\right|$ quantifies the rate of change of loss with respect to the feature.
    
    \item \textbf{Gradient-Based Attribution}: This approach directly leverages the optimization landscape. Features with large gradients contribute more to the optimization objective and therefore have higher predictive power.
    
    \item \textbf{Model-Agnostic Interpretability}: The gradient provides a local linear approximation of the model's decision boundary around a given input, making it interpretable.
    
    \item \textbf{Computational Efficiency}: Computing gradients is efficient using backpropagation, making this approach scalable for large datasets.
\end{enumerate}

\section{Summary}

We have analytically derived the gradient of the loss with respect to input features for a two-hidden-layer neural network:

\begin{equation}
    \frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}_1^T \left( g'(\mathbf{z}_1) \odot \left( \mathbf{W}_2^T \left( g'(\mathbf{z}_2) \odot \left( \mathbf{W}_3^T (\hat{\mathbf{y}} - \mathbf{y}) \right) \right) \right) \right)
\end{equation}

This expression shows how the gradient flows backward through the network:
\begin{enumerate}
    \item Start with output error: $\boldsymbol{\delta}_3 = \hat{\mathbf{y}} - \mathbf{y}$
    \item Propagate through output layer: $\mathbf{W}_3^T \boldsymbol{\delta}_3$
    \item Apply activation derivative: $g'(\mathbf{z}_2) \odot (\mathbf{W}_3^T \boldsymbol{\delta}_3)$
    \item Propagate through second hidden layer: $\mathbf{W}_2^T \boldsymbol{\delta}_2$
    \item Apply activation derivative: $g'(\mathbf{z}_1) \odot (\mathbf{W}_2^T \boldsymbol{\delta}_2)$
    \item Propagate through first hidden layer: $\mathbf{W}_1^T \boldsymbol{\delta}_1$
    \item Result: Gradient with respect to input $\frac{\partial L}{\partial \mathbf{x}}$
\end{enumerate}

The magnitude of these gradients, averaged across samples, provides a principled measure of feature importance that reflects each feature's contribution to the model's predictions.

\end{document}
"""

# Save the LaTeX content
with open('part_c_analytical_derivation.tex', 'w') as f:
    f.write(latex_derivation)

print("="*80)
print("Part C(a): Analytical Derivation")
print("="*80)
print("\n✓ LaTeX derivation saved to: part_c_analytical_derivation.tex")
print("\nKey Results:")
print("\n1. Gradient with respect to input features:")
print("   ∂L/∂x = W₁ᵀ [g'(z₁) ⊙ (W₂ᵀ [g'(z₂) ⊙ (W₃ᵀ (ŷ - y))])]")
print("\n   Step-by-step:")
print("   δ₃ = ŷ - y")
print("   δ₂ = g'(z₂) ⊙ (W₃ᵀ δ₃)")
print("   δ₁ = g'(z₁) ⊙ (W₂ᵀ δ₂)")
print("   ∂L/∂x = W₁ᵀ δ₁")
print("\n2. Feature importance measure:")
print("   Importance(xᵢ) = (1/N) Σ |∂L⁽ⁿ⁾/∂xᵢ|")
print("\n3. Justification:")
print("   - Measures sensitivity of loss to input changes")
print("   - Larger gradient → stronger influence on predictions")
print("   - Provides local linear approximation of decision boundary")
print("   - Computationally efficient using backpropagation")
print("\n" + "="*80)
print("\nTo compile the LaTeX document:")
print("  pdflatex part_c_analytical_derivation.tex")
print("="*80)
