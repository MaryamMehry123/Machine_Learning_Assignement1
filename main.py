"""
Penguin Species Classification using Support Vector Machine (SVM)

"""

###############################################################
# Import Required Libraries
###############################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from sklearn.preprocessing import label_binarize

from sklearn.metrics import (
    roc_curve,
    auc,
    roc_auc_score
)

from google.colab import drive #import necessary drive connection tools
drive.mount('/content/drive') #connecting the drive


###############################################################
# Load the Dataset
###############################################################

df = pd.read_csv("/content/drive/MyDrive/penguins_size.csv")

print(df.head())

print("\nShape of Dataset")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

###############################################################
# Remove Missing Values
###############################################################

df = df.dropna()

print("\nDataset Shape After Removing Missing Values")
print(df.shape)

print(df.head())

###############################################################
# Check Class Distribution
###############################################################

print("\nPenguin Species")

print(df["species"].unique())

print()

print(df["species"].value_counts())


###############################################################
# Boxplot
###############################################################

plt.figure(figsize=(10,6))

sns.boxplot(
    data=df[
        [
            "culmen_length_mm",
            "culmen_depth_mm",
            "flipper_length_mm",
            "body_mass_g"
        ]
    ]
)

plt.title("Feature Distribution")
plt.show()


###############################################################
# Detect Outliers
###############################################################

Q1 = df["culmen_depth_mm"].quantile(0.25)

Q3 = df["culmen_depth_mm"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["culmen_depth_mm"] < lower_bound) |
    (df["culmen_depth_mm"] > upper_bound)
]

print("\nPossible Outliers")

print(outliers[["culmen_depth_mm"]])


###############################################################
# Select Features and Target
###############################################################

X = df[
    [
        "culmen_length_mm",
        "culmen_depth_mm"
    ]
]

y = df["species"]

###############################################################
# Visualize the Dataset
###############################################################

plt.figure(figsize=(8,6))

for species in df["species"].unique():

    subset = df[df["species"] == species]

    plt.scatter(

        subset["culmen_length_mm"],

        subset["culmen_depth_mm"],

        label=species

    )

plt.xlabel("Culmen Length (mm)")

plt.ylabel("Culmen Depth (mm)")

plt.title("Penguin Dataset")

plt.legend()

plt.show()



print("Observation 1")
print("Gentoo penguins form a distinct cluster with generally lower culmen depth values, making them easier to distinguish from the other two species.")

print()

print("Observation 2")
print("Adelie and Chinstrap penguins show slight overlap in the central region, but overall the three species are reasonably well separated using culmen length and culmen depth.")


###############################################################
# Split the Dataset
###############################################################

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print()

print("Training Samples :", len(X_train))

print("Testing Samples  :", len(X_test))

###############################################################
# Apply Feature Scaling
###############################################################

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)



###############################################################
# Train Linear SVM Model
###############################################################

svm_model = SVC(

    kernel="linear",

    C=1

)

svm_model.fit(

    X_train_scaled,

    y_train

)


###############################################################
# Predict Test Data
###############################################################

y_pred = svm_model.predict(

    X_test_scaled

)

print("\nActual Species")

print(y_test.values)

print()

print("Predicted Species")

print(y_pred)


###############################################################
# Evaluate the Model
###############################################################

accuracy = accuracy_score(

    y_test,

    y_pred

)

print()

print("Linear SVM Accuracy")

print(accuracy)

cm = confusion_matrix(

    y_test,

    y_pred

)

print()

print("Confusion Matrix")

print(cm)

print()

print("Classification Report")

print(

    classification_report(

        y_test,

        y_pred

    )

)



###############################################################
# Show Misclassified Penguins
###############################################################

results = X_test.copy()

results["Actual Species"] = y_test.values

results["Predicted Species"] = y_pred

misclassified = results[

    results["Actual Species"] !=

    results["Predicted Species"]

]

print()

print("Misclassified Penguins")

print(misclassified)



###############################################################
# Visualize Linear SVM Decision Boundary
###############################################################

x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1

print(x_min, x_max)
print(y_min, y_max)

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.01),
    np.arange(y_min, y_max, 0.01)
)

Z = svm_model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = pd.Categorical(Z).codes
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))

plt.contourf(xx, yy, Z, alpha=0.3)

for species in np.unique(y_train):

    index = y_train == species

    plt.scatter(
        X_train_scaled[index,0],
        X_train_scaled[index,1],
        label=species,
        edgecolor="k"
    )

plt.xlabel("Culmen Length (Scaled)")
plt.ylabel("Culmen Depth (Scaled)")
plt.title("Linear SVM Decision Boundary")
plt.legend()
plt.show()


###############################################################
# Show Support Vectors
###############################################################

support_vectors = svm_model.support_vectors_

plt.figure(figsize=(8,6))

for species in np.unique(y_train):

    index = y_train == species

    plt.scatter(
        X_train_scaled[index,0],
        X_train_scaled[index,1],
        label=species
    )

plt.scatter(
    support_vectors[:,0],
    support_vectors[:,1],
    s=150,
    facecolors="none",
    edgecolors="k",
    linewidth=2,
    label="Support Vectors"
)

plt.xlabel("Culmen Length (Scaled)")
plt.ylabel("Culmen Depth (Scaled)")
plt.title("Support Vectors")
plt.legend()
plt.show()


###############################################################
# Predict a New Penguin
###############################################################

new_penguin = pd.DataFrame(
    [[45.0,17.5]],
    columns=[
        "culmen_length_mm",
        "culmen_depth_mm"
    ]
)

new_penguin_scaled = scaler.transform(new_penguin)

prediction = svm_model.predict(new_penguin_scaled)

print("Predicted Species :", prediction[0])


###############################################################
# Train RBF Kernel
###############################################################

svm_rbf = SVC(
    kernel="rbf",
    C=1,
    gamma="scale"
)

svm_rbf.fit(
    X_train_scaled,
    y_train
)

y_pred_rbf = svm_rbf.predict(
    X_test_scaled
)

rbf_accuracy = accuracy_score(
    y_test,
    y_pred_rbf
)

print()
print("RBF SVM Accuracy")
print(rbf_accuracy)

print()
print("Confusion Matrix")
print(confusion_matrix(y_test,y_pred_rbf))

print()
print("Classification Report")
print(classification_report(y_test,y_pred_rbf))


###############################################################
# Visualize RBF Decision Boundary
###############################################################

x_min, x_max = X_train_scaled[:,0].min()-1, X_train_scaled[:,0].max()+1
y_min, y_max = X_train_scaled[:,1].min()-1, X_train_scaled[:,1].max()+1

xx,yy = np.meshgrid(
    np.arange(x_min,x_max,0.01),
    np.arange(y_min,y_max,0.01)
)

Z = svm_rbf.predict(np.c_[xx.ravel(),yy.ravel()])
Z = pd.Categorical(Z).codes
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))

plt.contourf(xx,yy,Z,alpha=0.3)

for species in np.unique(y_train):

    index = y_train == species

    plt.scatter(
        X_train_scaled[index,0],
        X_train_scaled[index,1],
        label=species,
        edgecolor="k"
    )

plt.xlabel("Culmen Length (Scaled)")
plt.ylabel("Culmen Depth (Scaled)")
plt.title("RBF SVM Decision Boundary")
plt.legend()
plt.show()


###############################################################
# Compare Linear and RBF
###############################################################

comparison = pd.DataFrame({

    "Model":[
        "Linear SVM",
        "RBF SVM"
    ],

    "Accuracy":[
        accuracy,
        rbf_accuracy
    ]

})

print()
print(comparison)

###############################################################
# Test Different C Values
###############################################################

results = []

for c_value in [0.1,1,10,100]:

    model = SVC(
        kernel="linear",
        C=c_value
    )

    model.fit(
        X_train_scaled,
        y_train
    )

    prediction = model.predict(
        X_test_scaled
    )

    acc = accuracy_score(
        y_test,
        prediction
    )

    results.append([

        c_value,

        acc

    ])

comparison_table = pd.DataFrame(

    results,

    columns=[

        "C Value",

        "Accuracy"

    ]

)

print()
print(comparison_table)



###############################################################
# ROC Curve for Linear SVM
###############################################################

svm_model = SVC(
    kernel="linear",
    C=1,
    probability=True,
    random_state=42
)

svm_model.fit(
    X_train_scaled,
    y_train
)

y_probability = svm_model.predict_proba(
    X_test_scaled
)

class_names = svm_model.classes_

y_test_binary = label_binarize(
    y_test,
    classes=class_names
)

plt.figure(figsize=(8,6))

for i,class_name in enumerate(class_names):

    fpr,tpr,_ = roc_curve(
        y_test_binary[:,i],
        y_probability[:,i]
    )

    class_auc = auc(fpr,tpr)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{class_name} (AUC={class_auc:.3f})"
    )

plt.plot(
    [0,1],
    [0,1],
    "--",
    label="Random Classifier"
)

macro_auc = roc_auc_score(
    y_test,
    y_probability,
    multi_class="ovr",
    average="macro",
    labels=class_names
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"Linear SVM ROC Curve\nMacro AUC={macro_auc:.3f}")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print()
print("Linear Macro ROC-AUC")
print(macro_auc)




###############################################################
# ROC Curve for RBF SVM
###############################################################

svm_rbf = SVC(
    kernel="rbf",
    C=1,
    gamma="scale",
    probability=True,
    random_state=42
)

svm_rbf.fit(
    X_train_scaled,
    y_train
)

y_probability_rbf = svm_rbf.predict_proba(
    X_test_scaled
)

class_names = svm_rbf.classes_

y_test_binary = label_binarize(
    y_test,
    classes=class_names
)

plt.figure(figsize=(8,6))

for i,class_name in enumerate(class_names):

    fpr,tpr,_ = roc_curve(
        y_test_binary[:,i],
        y_probability_rbf[:,i]
    )

    class_auc = auc(fpr,tpr)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{class_name} (AUC={class_auc:.3f})"
    )

plt.plot(
    [0,1],
    [0,1],
    "r--",
    label="Random Classifier"
)

macro_auc_rbf = roc_auc_score(
    y_test,
    y_probability_rbf,
    multi_class="ovr",
    average="macro",
    labels=class_names
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"RBF SVM ROC Curve\nMacro AUC={macro_auc_rbf:.3f}")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print()
print("RBF Macro ROC-AUC")
print(macro_auc_rbf)


print("\n========== Final Observations ==========")

print("1. Both Linear SVM and RBF SVM achieved the same testing accuracy (97.01%), indicating that the selected features can be effectively classified using either kernel.")

print("2. The scatter plot and decision boundaries show that culmen length and culmen depth provide good separation among the three penguin species, although a small overlap exists between Adelie and Chinstrap.")

print("3. The confusion matrix and classification report indicate that most penguins were classified correctly, with only a few misclassifications occurring between Adelie and Chinstrap.")

print("4. Feature scaling helped improve the performance of the SVM models by ensuring that both features contributed equally during classification.")

print("5. The C-value experiment showed that C = 0.1 and C = 1 produced the highest testing accuracy (97.01%), while larger values (10 and 100) slightly reduced the model's performance.")

print("========================================")




