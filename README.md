🐧 Penguin Species Classification using SVM (Machine Learning Lab Project)
📌 Overview
This project applies Support Vector Machines (SVM) to classify three penguin species (Adelie, Chinstrap, and Gentoo) from the Palmer Penguins dataset using two morphological features: Culmen Length (mm) and Culmen Depth (mm). The experiment compares Linear SVM and RBF (Radial Basis Function) SVM, evaluates the impact of feature scaling and the regularization parameter C, and visualizes the dataset, decision boundaries, and support vectors.

Author: Maryam Mehry (222167)
Course: Machine Learning & Predictive Analysis — Asian University for Women
Instructor: Professor Kaushik Deb

📊 Dataset & Features
Property	Value
Dataset	Palmer Penguins
Selected Features	Culmen Length (mm), Culmen Depth (mm)
Classes	Adelie, Chinstrap, Gentoo
Missing Values	Removed using dropna()
🔑 Key Findings
1. Species Separability
Gentoo is the easiest species to separate, forming a distinct cluster with higher culmen length and lower culmen depth. It had zero misclassifications.

Adelie and Chinstrap show the most overlap, particularly around culmen length 43–47 mm and culmen depth 17–19 mm.

2. Model Performance
Both models achieved identical testing accuracy:

Model	Testing Accuracy
Linear SVM	97.01%
RBF SVM	97.01%
Because the selected features are already largely linearly separable, the extra flexibility of the RBF kernel did not improve accuracy.

3. Confusion Matrix
Adelie: 29/29 correctly classified

Chinstrap: 12/14 correctly classified (2 misclassified as Gentoo)

Gentoo: 24/24 correctly classified

Overall Accuracy: 97.01% (65/67)

4. Regularization Parameter (C)
C Value	Testing Accuracy
0.1	97.01%
1	97.01%
10	95.52%
100	95.52%
Higher values of C slightly reduced generalization, making C = 0.1 or 1 the best choices.

5. Why Feature Scaling Matters
SVM decision boundaries depend on distance calculations. Without scaling, features with larger numeric ranges would dominate. StandardScaler was applied so both features contributed equally, leading to stable and reliable classification.

6. Decision Boundaries & Support Vectors
Linear SVM: Produces straight decision boundaries.

RBF SVM: Produces slightly curved boundaries for more flexible fitting.

Support Vectors: Only the points closest to class boundaries influence the final classifier, demonstrating SVM's efficiency.

🛠️ Tech Stack
Python 3

Scikit-learn — SVM, StandardScaler, metrics

Pandas — data loading and cleaning

Matplotlib / Seaborn — visualization


Prepared by:
Maryam Mehry
