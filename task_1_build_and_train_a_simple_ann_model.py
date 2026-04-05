

# **Import Modules**
"""

import pandas as  pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras import layers

"""# **Read CSV Dataset**"""

df = pd.read_csv("Mobile_Price_Classification.csv")

df.head()
df.shape

"""# **Data Preparation**



"""

X = df.drop("price_range", axis=1)
y = df["price_range"]

"""# **Train/Test Split**"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25,  random_state=2
)

"""# **Data Scaling**"""

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

"""# **Build ANN Model**"""

model = tf.keras.Sequential()

# 1st Hidden Layer
model.add(layers.Dense(8, activation='relu', input_shape=(X_train.shape[1],)))

# 2nd Hidden Layer
model.add(layers.Dense(4, activation='relu'))

# 3rd Hidden  Layer
model.add(layers.Dense(1, activation='sigmoid'))

"""# **Compile Model**"""

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']

)

"""# **Evaluate Model**"""

loss, acc = model.evaluate(X_test,  y_test)
print("Accuracy", acc)

"""# **Save Weights**"""

model.save_weights("ann.weights.h5")