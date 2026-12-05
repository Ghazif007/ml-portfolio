import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,recall_score,precision_score,roc_auc_score
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

np.random.seed(8)
n=1200

links = np.random.poisson(2, n)
exclaim = np.random.poisson(1, n)
known_sender = np.random.binomial(1, 0.6, n)
has_free = np.random.binomial(1, 0.15, n)

score = 0.5*links + 0.6*exclaim + 2.0*has_free - 2.5*known_sender - 2.2
prob = 1 / (1 + np.exp(-score))
spam = np.random.binomial(1, prob)


df = pd.DataFrame({"links": links, "exclaim": exclaim, "known_sender": known_sender,
                   "has_free": has_free, "spam": spam})

X = df.drop("spam", axis=1)
Y = df["spam"]

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42)
model.fit(X_train, Y_train)

# ---------- NEW: scores instead of yes/no ----------
proba = model.predict_proba(X_test)[:, 1]
print(proba[:10].round(2))

# ---------- NEW: turn the knob yourself ----------
threshold = 0.2
my_pred = (proba >= threshold).astype(int)

print(confusion_matrix(Y_test, my_pred ))
print("Precision:", precision_score(Y_test, my_pred))
print("Recall:", recall_score(Y_test, my_pred))
print("AUC:", roc_auc_score(Y_test, proba ))

fpr, tpr, thresholds = roc_curve(Y_test, proba)

plt.plot(fpr, tpr, label="Spam model (AUC 0.88)")
plt.plot([0, 1], [0, 1], linestyle="--", label="Coin flip (AUC 0.5)")
plt.xlabel("False alarm rate (normal emails flagged)")
plt.ylabel("Recall (spam caught)")
plt.title("ROC curve")
plt.legend()
plt.savefig("C:/Users/Admin/Desktop/spam_roc_curve.png")
plt.show()