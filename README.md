## ☂️🌂🌞 Train Test 🌞🌂☂️
- Standard Benchmarking: The Iris datasets is a built-in toy dataset within SKLearn, making it easily accessible for testing algorithms without external files. It contains measurements for 150 iris flowers across three different species below: setosa, versicolor, and virginica.
- Linear vs. Non-Linear Separability: The Iris dataset is famous for show that while one class (Setosa) is linearly separables from the other, the remaining two (Versicolor and Virginica) overlap slightly. This teaches you when a simple linear model might fail.
- Introduction to PCA: There are four dimensions, Iris is the perfect candidate for Principal Component Analysis (PCA) to reduce the data to 2D. This is teaches you how to compress information while retaining the variance necessary to still distinguish the three species.
- Outlier Identification: Within the 150 samples, there are a few "rebel" flowers that sit closer to the wrong cluster. Hence, this allows students to practice Box Plots and Z-Score analysis for decide whether a point is a natural variation or a measurement error.
- Impact of Data Shuffling: The Iris dataset in SKLearn is often sorted by class (all Setosa first, then Versicolor). Henc, this provides a "gotcha" moment for students: if they don't shuffle their data before splitting, their training set might be contain zero examples of one species, causing the model to fail spectacularly.
- Confusion Matrix Interpretation: With three species, the Confusion Matrix becomes a $3 \times 3$ grid. In addition, the teacher student how to read "off-diagonal" and also errors specifically observing that to the models rarely confuses Setosa with others, but often confuses the other two.
- Hyperparameter Tuning with GridSearch: Because the dataset is so tiny, running a GridSearchCV or just like RandomizedSearchCV takes milliseconds. These ideal environment to learn how to tune "K" in KNN and "C" and "Gamma" in an SVM without waiting for hours of compute time.
- Probabilistic Outputs: Instead of just predicting a label, Iris is great for learning about predict_proba. Hence, those can see how a models be will be 99% sure about a Setosa, but like only 55% sure when deciding between a Versicolor and a Virginicas.
- Feature Selection & Importance: With only four features (sepal length, sepal width, petal length, and petal width), it is easy to test which measurements actually drive predictions. Students quickly discover that petal measurements are much stronger indicators of species than sepal measurements, providing a clear introduction to correlation matrices and feature importance scores.
- Normalization & Scaling: Algorithms like KNN or SVM are sensitive to the magnitude of the features. In addition, with the most of sepal lengths is generally larger more than petal widths, like Iris is a perfect conbination sandbox for practicing Min-Max Scaling or Standardization to see how they impact distance-based calculation.
- Multiclass Classification Nuance: Unlike binary sets (Titanic's Survived/Died), Iris requires a model to distinguish between three classes. This introduces beginners to techniques like One-vs-Rest (OvR) or One-vs-One (OvO) strategies and the "Softmax" function in neural networks.
- The "Curse of Dimensionality" (Mini-Version): While 4 features isn't many, comparing them (Sepal Length/Width vs. Petal Length/Width) teaches students about feature correlation. It’s an entry point to understanding why adding more features doesn't always lead to better models if they are redundant.
- Historical Context & Ethics: Published in 1936, this dataset is a piece of statistical history that bridged the gap between biology and data science. Discussing its origin allows students to touch upon the evolution of "Fisher’s Linear Discriminant" and the early roots of modern classification.
- Cross-Validation Necessity: Because the total sample size is so small (only 150 rows), a single train-test split can be misleading. This provides like a natural segue into K-Fold Cross-Validation, ensuring the model generalizes well across all subsets of the tiny data.
- Sensitivity to K-Neighbors: Iris is the go-to dataset for learning the K-Nearest Neighbors (KNN) algorithm. Because of the slight overlap between Versicolor and Virginica, changing a the $k$ value (e.g., $k=1$ vs. $k=15$) visibly demonstrates the trade-off between overfitting and underfitting.
- Balanced Class Distribution: The dataset is perfectly balanced with exactly 50 samples for each of the three species. This allows you to evaluate model performance using accuracy without the complications of "class imbalance" that plague real-world data.
- Decision Boundary Visualization: Since there are only a few features, it is easy to plot 2D decision boundaries for different algorithms like Decision Trees or KNN. Seeing these geometric shapes helps you intuitively understand how a "linear" vs. a "non-linear" kernel actually carves up the feature space.
- Petal vs. Sepal Importance: Exploratory Data Analysis (EDA) typically reveals that petal measurements are much more "informative" than sepal measurements for classifications. Beginners can use this to practice Feature Selection, observing how accuracy changes when certain columns are dropped.
- Outlier Resilience Training: Because the measurements were collected in a controlled environment by Ronald Fisher, also the data contains very few anomalies or "dirty" entries. This makes it an ideal baseline to see how a model performs under "perfect" conditions before introducing messy data.
- The Curse of Dimensionality (in Reverse): With only 4 features (sepal length/width, petal length/width), the Iris dataset is a perfect sandbox for Data Visualization. You can plot 2D and 3D scatter plots to actually see the clusters before you even run a model.
- Visualizing Decision Boundaries: Because the data can be easily projected onto two features (like petal length and petal width), learners can plot 2D decision boundary maps. Seeing how different models draw those lines—straight cuts for Logistic Regression, blocky boxes for Decision Trees, or smooth curves for RBF SVMs—makes algorithm behavior intuitively obvious.
- The 80/20 Rule: When performing a train-test split, practitioners typically reserve from 20% to 30% of the data for testing. Since the dataset is small, using a random_state is crucial to ensure your results are reproducible and not just a "lucky" shuffle.
- Multiclass Classification Nuance: Unlike binary datasets (like Titanic or Spam detection), hence Iris forces you to handle three classes. This introduces concepts like "One-vs-Rest" (OvR) or "One-vs-One" (OvO) strategies when using algorithms that aren't natively multiclass.
- Feature Correlation: The dataset is a classic example for studying high correlation. For instance, petal length and petal width are strongly correlated, which provides an excellent opportunity to practice dimensionality reduction techniques like PCA.
- Unit Consistency: All physical measurements are recorded in centimeters (cm). Because the features are on the same scale, you all can often skip the rigorous "feature scaling" (standardization/normalization) required by datasets with mixed units, though it’s still good practice to check.
- Multiclass Classification Baseline: Unlike many binary datasets (Yes/No), Iris presents a multiclass problem. This forces you to move beyond simple logistic regression and explore how models like Random Forests or SVMs handle three distinct categories.
- Feature Composition: Each sample in the dataset consists of four numerical features: sepal length, sepal width, petal length, and petal width. All these features are stored in a NumPy array, allowing for efficient mathematical operations during the training process.
- Fixed Dimensions: The dataset has a consistent shape of $(150, 4)$, meaning 150 rows (samples) and 4 columns (features). This predictability makes it perfect for debugging your data pipelines or reshaping logic.
- Target Labels: The dataset includes a target array that maps each sample to an integer representing its specific species. This categorical data is what your machine learning model will attempt to predict based on the physical dimensions.
- Dictionary-Like Structure: When you call load_iris(), the data is returned as a "Bunch" object, which behaves similarly to a Python dictionary. You can access the raw data using keys like .data for features and .target for the classification labels.
- The "Bunch" Metadata: Beyond just data and targets, the Scikit-Learn Bunch object includes feature_names and target_names. These provide the actual strings (like "sepal length (cm)") so your final model outputs and plots are human-readable.
- Class Balance: The Iris set is perfectly balanced, with exactly 50 samples for each of the three species. This means you don't have to worry about "synthetic oversampling" or biased models that favor a majority class.
- Data Exploration: Because the datasets is small and balanced, it is ideal for visualizing how different classes overlap in feature space. Analysts often use this data to practice scatter plots and pair plots before moving to more complex sets.
- Model Evaluation: Developers frequently use this set to practice splitting data into training and testing subsets using functions like train_test_split. This helps in understanding how to measure accuracy, precision, and recall on a multiclass classification problem.
- Dimensionality Reduction: Because the dataset features four dimensions, it is a popular choice for practicing PCA (Principal Component Analysis) or t-SNE. These techniques allow you to compress the data into a 2D or 3D plot to visually see how distinct the species clusters are.
- Preprocessing Practice: The Iris dataset is excellent for learning about feature scaling and normalizations. Since the measurements are all in centimeters and on a similar scale, it provides a safe environment to observe how different scaling methods affect model performance.
- Split the dataset using the Train Test Split function from the SKLearn library.
- Preventing Overfitting: The primary goal of splitting data is to ensure your model generalizes well to new, unseen data. If you train and test on the same data, the model might simply "memorize" the answers (overfitting) rather than learning the underlying patterns.
- Linear Separability: The Setosa species is linearly separable from the other two, meaning a simple straight line (or hyperplane) can perfectly isolate it. However, Versicolor and Virginica often overlap, providing a great test for non-linear classifiers.
- The 80/20 Rule: A common convention is to use 80% of the data for training and 20% for testing. For a small dataset like Iris (150 samples), this gives you 120 samples to learn from and 30 samples to validate the model's accuracy.
- Reproducibility with random_state: Since the split is randomized, your results could change every time you run the code. By setting a random_state (e.g., random_state=42), you ensure the split is identical every time, which is vital for debugging and comparing different models.
- Feature Scaling Sensitivity: While the four features are measured in centimeters (cm), their ranges differ (e.g., petals are generally much smaller than sepals). Using a StandardScaler can help algorithms like K-Nearest Neighbors (KNN) perform more accurately.
- Stratification for Balance: Because the Iris dataset is perfectly balanced (50 samples per species), you should use the stratify parameter. This ensures that both your training and testing sets maintain the same proportion of each species as the original dataset, preventing a "biased" test set.
- Shuffle by Default: By default, train_test_split shuffles the data before splitting. This is crucial for Iris because the raw dataset is often ordered by species; without shuffling, your training set might contain only two species, while the test set contains only the third, leading to a total model failure.
- Four-Way Output Unpacking: The train_test_split function returns four distinct subsets in a specific order: X_train, X_test, y_train, and y_test. It is critical to unpack them in this exact order to avoid feeding your labels into the feature processor or vice-versa.
- Feature Scaling Sensitivity: If you plan to use algorithms like SVM or K-Nearest Neighbors, you must split your data before applying scalers (like StandardScaler). You should "fit" the scaler only on the training set to prevent "data leakage," where information from the test set sneaks into the training process.
- The Validation Set Extension: For more complex projects, a two-way split isn't enough. You often split the data into three parts: Training (to build the model), Validation (to tune hyperparameters), and Testing (the final "gold standard" check). With Iris, this might look like a 60/20/20 split.
- Memory Efficiency: While the Iris dataset is tiny, train_test_split creates copies of the data. For massive datasets (gigabytes in size), data scientists often use indices or "generators" to split data without duplicating the memory footprint, ensuring the system doesn't crash.
- Checking the Shape: A mandatory "sanity check" after splitting is to use the .shape attribute on your new arrays. For an 80/20 split on Iris, you should verify that X_train.shape returns (120, 4) and X_test.shape returns (30, 4), ensuring no rows were lost in the process.
- Multiclass Classification: Because there are some three species to predict, it is a classic example of a like multiclass classification problem rather than a binary one.
- Multiclass Evaluation Metrics: Beyond basic accuracy, Iris teaches how to properly calculate and interpret precision, recall, and F1-score when there are more than two classes. It provides a clean environment to compare macro-averaging, micro-averaging, and weighted-averaging strategies.
- Stratified Sampling: Because the dataset has a balanced 50-50-50 split across the three species, a random train-test split can accidentally skew the class proportions in a small sample. This makes Iris a classic example for practicing stratify=y in train_test_split to ensure every subset maintains the exact same class ratio.
- Cross-Validation Stability: With only 150 rows, a single train-test split can swing wildly depending on which flowers land in the test set. Iris makes it straightforward to compare k-fold and repeated stratified cross-validation so students see how average scores and standard deviations stabilize evaluation.
- Calibration Curves & Thresholding: Even when a classifier gets the argmax class right, its confidence scores can be over- or under-calibrated. Iris lets learners plot reliability diagrams and inspect how temperature scaling or probability calibration shifts confidence on the overlapping Versicolor and Virginica samples.
- Overfitting vs. Underfitting Demos: Training a deep decision tree or high-degree polynomial model on 150 samples quickly reveals memorization—near-perfect training scores paired with choppy boundaries or weaker validation accuracy. It gives a clean sandbox to compare max_depth, pruning, and regularization.

```
import sklearn
from sklearn import datasets
```

## ☂️🌂🌞 Load Iris Dataset 🌞🌂☂️
- The sklearn library provides the iris dataset, which is a dataset that is commonly used for classification problems.
- This dataset has 150 samples.
- Three Target Classes: The dataset contains three species of iris flowers: Iris setosa, Iris virginica, and Iris versicolor (50 samples each).
- Historical Significance: Introduced by British biologist Ronald Fisher in 1936, it remains one of the most famous datasets in the history of statistics and machine learning.

```
iris = datasets.load_iris()
```

## ☂️🌂🌞 Separate Attributes and Labels on Dataset Slices 🌞🌂☂️
- The iris dataset from the Sklearn library cannot be directly used by an ML model.
- In accordance with what was discussed in the previous module, we must separated attributes and labels in the dataset.
- No Missing Values: It is a "clean" dataset with no missing data points, making it perfect for beginners to practice model building immediately.
  
```
x=iris.data
y=iris.target

from sklearn.model_selection import train_test_split
```
 
## ☂️🌂🌞 Dividing the Dataset into Training and Testing 🌞🌂☂️
- To create a train set and test set we just call the train_test_split function.
- Train test split has parameters x, namely the attributes of the dataset, y, namely the target dataset, and test_size, namely the percentage of the test set from the complete datasets.
- Train test split returns 4 values namely, attributes of the train set, attributes of the test set, targets of the train set, and targets of the test set.
  
```
x_train,
x_test,
y_train,
y_test = train_test_split(x, y, test_size=0.2, random_state=1)
```

## ☂️🌂🌞 Calculate The Length or Amount of Data in Each Split Directory 🌞🌂☂️
- When we print the length of x_test, we can see that the length of the test set attribute is 30 samples, hence according to the parameters we entered in the train_test_split function, namely 0.2 or 20% of 150 samples.
- The code to print the length of x_test is as below.
  
```
print(len(x))
print(len(x_train))
print(len(x_test))
print(len(y_train))
print(len(y_test))
```

## ☂️🌂🌞 Output 🌞🌂☂️
The following is the output of the code as shown below.
```
150
120
30
120
30
```

![image](https://github.com/diantyapitaloka/Sklearn-Traintest/assets/147487436/61ab5605-73b7-44fb-8d02-f58e6d0a0e7e)

## ☂️🌂🌞 Licences 🌞🌂☂️
Copyright by Diantya Pitaloka
