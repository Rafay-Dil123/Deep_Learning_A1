"""
Question 2: Bias Gradients, Parameter Sharing, and Activation Effects
Deep Learning Assignment 1
"""

latex_question2 = r"""
\documentclass[12pt]{article}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{geometry}
\usepackage{tikz}
\usepackage{algorithm}
\usepackage{algorithmic}
\geometry{margin=1in}

\title{Question 2: Shared Bias Gradient Derivation\\Deep Learning Assignment 1}
\author{}
\date{}

\begin{document}

\maketitle

\section{Problem Setup}

Consider a feedforward neural network with a \textbf{shared bias parameter} $\mathbf{b} \in \mathbb{R}^m$ used in both hidden and output layers. The network is defined as follows:

\subsection{Forward Pass}

For input-output pair $(\mathbf{x}, \mathbf{y})$:

\begin{align}
    \mathbf{h}_1 &= g(\mathbf{W}\mathbf{x} + \mathbf{b}) \label{eq:h1} \\
    \hat{\mathbf{y}} &= g_1(\mathbf{U}\mathbf{h}_1 + \mathbf{b}) \label{eq:yhat} \\
    L &= \ell(\hat{\mathbf{y}}, \mathbf{y}) \label{eq:loss}
\end{align}

where:
\begin{itemize}
    \item $\mathbf{x} \in \mathbb{R}^d$ is the input feature vector
    \item $\mathbf{y} \in \mathbb{R}^k$ is the target vector
    \item $\mathbf{W} \in \mathbb{R}^{m \times d}$ is the first layer weight matrix
    \item $\mathbf{U} \in \mathbb{R}^{k \times m}$ is the output layer weight matrix
    \item $\mathbf{b} \in \mathbb{R}^m$ is the \textbf{shared bias vector} (used in both layers)
    \item $g(\cdot)$ is the hidden layer activation function (element-wise)
    \item $g_1(\cdot)$ is the output layer activation function (element-wise)
    \item $\ell(\cdot, \cdot)$ is a differentiable loss function
    \item Assume $m = k$ (hidden and output dimensions are equal)
\end{itemize}

\section{Derivation of Shared Bias Gradient}

\subsection{Step 1: Identify All Paths Through Which $\mathbf{b}$ Influences $L$}

The bias parameter $\mathbf{b}$ appears in \textbf{two locations}:
\begin{enumerate}
    \item In the hidden layer pre-activation: $\mathbf{z}_1 = \mathbf{W}\mathbf{x} + \mathbf{b}$
    \item In the output layer pre-activation: $\mathbf{z}_2 = \mathbf{U}\mathbf{h}_1 + \mathbf{b}$
\end{enumerate}

Therefore, the total derivative of $L$ with respect to $\mathbf{b}$ must account for \textbf{both paths}:

\begin{equation}
    \frac{\partial L}{\partial \mathbf{b}} = \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_2} + \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_1} \label{eq:total_grad}
\end{equation}

\subsection{Step 2: Compute Gradient via Output Layer (First Path)}

\subsubsection{2.1: Gradient at Output}

Let $\mathbf{z}_2 = \mathbf{U}\mathbf{h}_1 + \mathbf{b}$ be the pre-activation at the output layer.

By the chain rule:
\begin{equation}
    \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_2} = \frac{\partial L}{\partial \mathbf{z}_2} \cdot \frac{\partial \mathbf{z}_2}{\partial \mathbf{b}}
\end{equation}

Since $\mathbf{z}_2 = \mathbf{U}\mathbf{h}_1 + \mathbf{b}$:
\begin{equation}
    \frac{\partial \mathbf{z}_2}{\partial \mathbf{b}} = \mathbf{I}_{m \times m}
\end{equation}

where $\mathbf{I}$ is the identity matrix.

Define the output layer gradient:
\begin{equation}
    \boldsymbol{\delta}_2 = \frac{\partial L}{\partial \mathbf{z}_2} = \frac{\partial L}{\partial \hat{\mathbf{y}}} \odot g_1'(\mathbf{z}_2)
\end{equation}

where $\odot$ denotes element-wise multiplication.

Therefore:
\begin{equation}
    \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_2} = \boldsymbol{\delta}_2 \label{eq:grad_path1}
\end{equation}

\subsection{Step 3: Compute Gradient via Hidden Layer (Second Path)}

\subsubsection{3.1: Backpropagate Through Output Layer}

The gradient flows from the output layer back to the hidden layer:
\begin{align}
    \frac{\partial L}{\partial \mathbf{h}_1} &= \frac{\partial L}{\partial \mathbf{z}_2} \cdot \frac{\partial \mathbf{z}_2}{\partial \mathbf{h}_1} \\
    &= \boldsymbol{\delta}_2 \mathbf{U}^T
\end{align}

\subsubsection{3.2: Gradient at Hidden Layer}

Let $\mathbf{z}_1 = \mathbf{W}\mathbf{x} + \mathbf{b}$ be the pre-activation at the hidden layer.

The gradient at the hidden layer pre-activation is:
\begin{align}
    \boldsymbol{\delta}_1 &= \frac{\partial L}{\partial \mathbf{z}_1} \\
    &= \frac{\partial L}{\partial \mathbf{h}_1} \odot g'(\mathbf{z}_1) \\
    &= (\boldsymbol{\delta}_2 \mathbf{U}^T) \odot g'(\mathbf{z}_1)
\end{align}

\subsubsection{3.3: Gradient with Respect to $\mathbf{b}$ via Hidden Layer}

Since $\mathbf{z}_1 = \mathbf{W}\mathbf{x} + \mathbf{b}$:
\begin{equation}
    \frac{\partial \mathbf{z}_1}{\partial \mathbf{b}} = \mathbf{I}_{m \times m}
\end{equation}

Therefore:
\begin{equation}
    \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_1} = \boldsymbol{\delta}_1 = (\boldsymbol{\delta}_2 \mathbf{U}^T) \odot g'(\mathbf{z}_1) \label{eq:grad_path2}
\end{equation}

\subsection{Step 4: Combine Gradient Contributions}

The total gradient of $L$ with respect to the shared bias $\mathbf{b}$ is the sum of contributions from both paths:

\begin{align}
    \frac{\partial L}{\partial \mathbf{b}} &= \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_2} + \frac{\partial L}{\partial \mathbf{b}}\bigg|_{\text{via } \mathbf{z}_1} \\
    &= \boldsymbol{\delta}_2 + \boldsymbol{\delta}_1 \\
    &= \boldsymbol{\delta}_2 + \left[ (\boldsymbol{\delta}_2 \mathbf{U}^T) \odot g'(\mathbf{z}_1) \right]
\end{align}

\subsection{Final Result}

\begin{equation}
    \boxed{\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta}_2 + \left[ (\boldsymbol{\delta}_2 \mathbf{U}^T) \odot g'(\mathbf{z}_1) \right]}
\end{equation}

where:
\begin{itemize}
    \item $\boldsymbol{\delta}_2 = \frac{\partial L}{\partial \hat{\mathbf{y}}} \odot g_1'(\mathbf{z}_2)$ is the output layer gradient
    \item $g'(\mathbf{z}_1)$ is the derivative of the hidden layer activation
    \item The first term comes from the direct path through the output layer
    \item The second term comes from the indirect path through the hidden layer
\end{itemize}

\section{Key Observations}

\subsection{Multiple Gradient Paths}

When a parameter appears multiple times in the computation graph:
\begin{itemize}
    \item Each occurrence creates a separate gradient path
    \item The total gradient is the \textbf{sum} of all path contributions
    \item This is a direct consequence of the multivariate chain rule
\end{itemize}

\subsection{Gradient Magnitude Scaling}

The gradient magnitude for the shared bias is:
\begin{equation}
    \left\| \frac{\partial L}{\partial \mathbf{b}} \right\| = \| \boldsymbol{\delta}_2 + \boldsymbol{\delta}_1 \|
\end{equation}

This can be larger than gradients for non-shared parameters because:
\begin{itemize}
    \item Two gradient contributions are summed
    \item Potential for constructive interference (gradients align)
    \item Or destructive interference (gradients cancel)
\end{itemize}

\subsection{Comparison: Shared vs Independent Biases}

\textbf{Shared-bias model:}
\begin{itemize}
    \item Single bias parameter: $\mathbf{b} \in \mathbb{R}^m$
    \item Gradient: $\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta}_2 + \boldsymbol{\delta}_1$
    \item Number of parameters: $m$
\end{itemize}

\textbf{Independent-bias model:}
\begin{itemize}
    \item Two bias parameters: $\mathbf{b}_1 \in \mathbb{R}^m$, $\mathbf{b}_2 \in \mathbb{R}^k$
    \item Gradients: $\frac{\partial L}{\partial \mathbf{b}_1} = \boldsymbol{\delta}_1$, $\frac{\partial L}{\partial \mathbf{b}_2} = \boldsymbol{\delta}_2$
    \item Number of parameters: $m + k = 2m$ (assuming $m = k$)
\end{itemize}

\section{Optimization and Convergence Analysis}

\subsection{Question: Does bias sharing affect convergence speed or stability?}

\textbf{Answer: YES}

\subsection{Justification}

\subsubsection{1. Gradient Magnitude Scaling}

The shared bias receives gradients from \textbf{multiple sources}:
\begin{equation}
    \left\| \frac{\partial L}{\partial \mathbf{b}} \right\| \approx \| \boldsymbol{\delta}_2 \| + \| \boldsymbol{\delta}_1 \|
\end{equation}

This typically results in \textbf{larger gradient magnitudes} compared to independent biases.

\textbf{Impact:}
\begin{itemize}
    \item Larger gradients $\Rightarrow$ larger parameter updates
    \item Can lead to \textbf{faster initial convergence}
    \item But may cause \textbf{instability} or \textbf{oscillations} if learning rate is not adjusted
    \item Requires careful learning rate tuning
\end{itemize}

\subsubsection{2. Parameter Coupling}

The shared bias creates \textbf{coupling between layers}:
\begin{itemize}
    \item Changes to $\mathbf{b}$ affect \textbf{both} $\mathbf{h}_1$ and $\hat{\mathbf{y}}$
    \item Updates must satisfy constraints from both layers simultaneously
    \item Loss surface becomes more \textbf{coupled} and \textbf{constrained}
\end{itemize}

\textbf{Impact:}
\begin{itemize}
    \item Can improve regularization (fewer degrees of freedom)
    \item May slow convergence if layers require conflicting bias values
    \item Creates potential for \textbf{gradient conflicts} (destructive interference)
\end{itemize}

\subsubsection{3. Effective Degrees of Freedom}

\textbf{Shared-bias model:}
\begin{itemize}
    \item Fewer parameters: $m$ instead of $2m$
    \item Lower model capacity
    \item Stronger regularization effect
    \item May underfit complex patterns
\end{itemize}

\textbf{Independent-bias model:}
\begin{itemize}
    \item More parameters: $2m$
    \item Higher model capacity
    \item Greater flexibility for each layer
    \item May overfit on small datasets
\end{itemize}

\textbf{Impact on Convergence:}
\begin{itemize}
    \item Shared bias may converge \textbf{faster on simple tasks} (fewer parameters to optimize)
    \item Independent biases may converge \textbf{faster on complex tasks} (more expressive power)
\end{itemize}

\subsubsection{4. Conditioning and Hessian Properties}

The loss function's Hessian (second-order derivatives) is affected by parameter sharing:

For shared bias:
\begin{equation}
    \frac{\partial^2 L}{\partial \mathbf{b}^2} = \frac{\partial^2 L}{\partial \mathbf{z}_2^2} + \frac{\partial^2 L}{\partial \mathbf{z}_1^2} + \text{cross terms}
\end{equation}

The cross terms introduce \textbf{additional curvature}, potentially:
\begin{itemize}
    \item Worsening the condition number (ill-conditioning)
    \item Creating saddle points or local minima
    \item Slowing convergence near optimum
\end{itemize}

\textbf{Impact:}
\begin{itemize}
    \item May require \textbf{adaptive optimizers} (Adam, RMSprop) for stability
    \item Plain SGD may struggle with poorly conditioned loss surface
\end{itemize}

\subsection{Summary of Effects}

\begin{center}
\begin{tabular}{|l|l|l|}
\hline
\textbf{Aspect} & \textbf{Shared Bias} & \textbf{Independent Bias} \\
\hline
Gradient Magnitude & Larger (summed) & Smaller (separate) \\
\hline
Convergence Speed & Faster (simple) / Slower (complex) & Moderate \\
\hline
Stability & Less stable (higher gradients) & More stable \\
\hline
Degrees of Freedom & Lower (regularization) & Higher (flexibility) \\
\hline
Conditioning & Potentially worse & Better \\
\hline
Learning Rate Sensitivity & Higher & Lower \\
\hline
\end{tabular}
\end{center}

\subsection{Conclusion}

\textbf{Bias sharing DOES affect convergence:}

\begin{itemize}
    \item \textbf{Positive effects:}
    \begin{itemize}
        \item Fewer parameters $\Rightarrow$ faster convergence on simple tasks
        \item Built-in regularization $\Rightarrow$ better generalization
        \item Larger gradients $\Rightarrow$ potentially faster initial progress
    \end{itemize}
    
    \item \textbf{Negative effects:}
    \begin{itemize}
        \item Gradient magnitude scaling $\Rightarrow$ requires careful learning rate tuning
        \item Parameter coupling $\Rightarrow$ potential gradient conflicts
        \item Reduced flexibility $\Rightarrow$ may slow convergence on complex tasks
        \item Worse conditioning $\Rightarrow$ less stable optimization
    \end{itemize}
\end{itemize}

\textbf{Practical Recommendation:}
In modern deep learning, \textbf{independent biases} are preferred because:
\begin{enumerate}
    \item Greater model flexibility
    \item Easier optimization (no coupling)
    \item More stable training dynamics
    \item Better conditioning of loss surface
\end{enumerate}

However, bias sharing can be beneficial for:
\begin{enumerate}
    \item Small datasets (regularization)
    \item Resource-constrained settings (fewer parameters)
    \item Tasks where layers should share bias terms (e.g., shift invariance)
\end{enumerate}

\end{document}
"""

# Save the LaTeX content
with open('question2_shared_bias_derivation.tex', 'w') as f:
    f.write(latex_question2)

print("="*80)
print("Question 2: Shared Bias Gradient Derivation")
print("="*80)
print("\n✓ LaTeX derivation saved to: question2_shared_bias_derivation.tex")

print("\n" + "="*80)
print("KEY RESULTS:")
print("="*80)

print("\n1. GRADIENT FORMULA:")
print("   ∂L/∂b = δ₂ + [(δ₂Uᵀ) ⊙ g'(z₁)]")
print("\n   where:")
print("   - δ₂: output layer gradient")
print("   - First term: direct path through output layer")
print("   - Second term: indirect path through hidden layer")

print("\n2. MULTIPLE GRADIENT PATHS:")
print("   - Shared parameter appears in 2 locations")
print("   - Each creates a separate gradient contribution")
print("   - Total gradient = sum of all paths")

print("\n3. CONVERGENCE EFFECTS:")
print("   ✓ YES, bias sharing affects convergence")
print("\n   Positive effects:")
print("   • Fewer parameters → faster on simple tasks")
print("   • Built-in regularization")
print("   • Larger gradients → faster initial progress")
print("\n   Negative effects:")
print("   • Requires careful learning rate tuning")
print("   • Parameter coupling → potential conflicts")
print("   • Reduced flexibility → slower on complex tasks")
print("   • Worse conditioning → less stable")

print("\n4. PRACTICAL RECOMMENDATION:")
print("   → Use INDEPENDENT biases in modern deep learning")
print("   → Exception: small datasets or resource constraints")

print("\n" + "="*80)
print("To compile the LaTeX document:")
print("  pdflatex question2_shared_bias_derivation.tex")
print("="*80)

print("\n" + "="*80)
print("QUESTION 2 COMPLETED SUCCESSFULLY!")
print("="*80)
