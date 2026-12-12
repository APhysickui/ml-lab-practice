import numpy as np
import pandas as pd

class WeakClassifier:
    def __init__(self):
        self.tree = None 
        self.alpha = None
    
    def best_split(self, X, y, sample_weight):
        ''' 
        Find the optimal feature and threshold for splitting the data using Gini impurity.

        Args:
            X (pd.DataFrame): Data features, shape (n_samples, n_features).
            y (pd.Series): Data labels, shape (n_samples,).
            sample_weight (np.ndarray): Sample weights, shape (n_samples,).

        Returns:
            best_feature (str): Name of the feature selected for the split.
            best_threshold (float or int): Optimal threshold for the split.
            best_splits (tuple): Tuple containing masks for left and right splits (np.ndarray, np.ndarray).
        '''
        # TODO: Implement the function to find the best feature, threshold and splits to split the data based on the Gini impurity.
        labels = np.asarray(y)
        weights = np.asarray(sample_weight, dtype=float)
        total_weight = weights.sum()

        best_score = float("inf")
        best_feature = None
        best_threshold = None
        best_splits = None

        for feature in X.columns:
            column = X[feature].to_numpy()
            values = np.unique(column)

            for low, high in zip(values[:-1], values[1:]):
                threshold = (float(low) + float(high)) / 2
                left = column <= threshold
                right = ~left

                left_weight = weights[left].sum()
                right_weight = weights[right].sum()
                if left_weight == 0 or right_weight == 0:
                    continue

                score = 0.0
                for mask, node_weight in ((left, left_weight), (right, right_weight)):
                    node_labels = labels[mask]
                    node_weights = weights[mask]

                    p_pos = node_weights[node_labels == 1].sum() / node_weight
                    p_neg = node_weights[node_labels == -1].sum() / node_weight
                    gini = 1 - p_pos**2 - p_neg**2
                    score += (node_weight / total_weight) * gini

                if score < best_score:
                    best_score = score
                    best_feature = feature
                    best_threshold = threshold
                    best_splits = (left, right)
        
        return best_feature, best_threshold, best_splits
        
        
    def fit(self, X, y, sample_weight):
        '''  
        Train the weak classifier on the data.

        Args:
            X (pd.DataFrame): Data features, shape (n_samples, n_features).
            y (pd.Series): Data labels, shape (n_samples,).
            sample_weight (np.ndarray): Sample weights, shape (n_samples,).

        Returns:
            None: Updates self.tree with the trained decision tree structure.
        '''
        best_feature, best_threshold, best_splits = self.best_split(X, y, sample_weight)
        # TODO: Create the tree as a nested dictionary
        feature, threshold, splits = best_feature,best_threshold,best_splits
        labels = np.asarray(y)
        weights = np.asarray(sample_weight, dtype=float)

        if feature is None:
            vote = np.dot(weights, labels)
            self.tree = {"label": 1 if vote >= 0 else -1}
            return

        left, right = splits
        left_vote = np.dot(weights[left], labels[left])
        right_vote = np.dot(weights[right], labels[right])

        self.tree = {
            "feature": feature,
            "threshold": threshold,
            "left": {"label": 1 if left_vote >= 0 else -1},
            "right": {"label": 1 if right_vote >= 0 else -1},
        }


    def predict(self, x):
        '''  
        Predict labels for the given data.

        Args:
            x (pd.DataFrame): Data features for prediction, shape (n_samples, n_features).

        Returns:
            predict_labels (np.ndarray): Predicted labels, shape (n_samples,).
        '''

        # Initialize list to store prediction results
        predict_labels = []

        # Predict label for each sample
        for i in range(len(x)):
            sample = x.iloc[i,:]

            # TODO: Predict the label of the sample
            if "label" in self.tree:
                label = self.tree["label"]
            else:
                feature = self.tree["feature"]
                threshold = self.tree["threshold"]
                branch = "left" if sample[feature] <= threshold else "right"
                label = self.tree[branch]["label"]

            predict_labels.append(label)
        
        return np.array(predict_labels)
    
    
class Adaboost:
    def __init__(self, n_estimators=10):
        '''
        Initialize the Adaboost classifier.

        Args:
            n_estimators (int): Number of weak classifiers in the ensemble.
        '''
        # Number of weak classifiers to use
        self.n_estimators = n_estimators
        # List to store each weak classifier
        self.clfs = []
    
    # AdaBoost training process
    def fit(self, X, y):
        '''  
        Train the Adaboost ensemble.

        Args:
            X (pd.DataFrame): Data features, shape (n_samples, n_features).
            y (pd.Series): Data labels, shape (n_samples,).

        Returns:
            None: Updates the list of weak classifiers (self.clfs).
        '''
        self.clfs = []
        n_samples, m_features = X.shape
    
        # Initialize weights for each sample
        w = np.ones(n_samples) / n_samples

        # Train each weak classifier
        for _ in range(self.n_estimators):
            clf = WeakClassifier()

            # 1. Fit the weak classifier using the current weights
            clf.fit(X, y, w)

            # TODO: 2. Predict the labels of the data using the weak classifier
            predictions = clf.predict(X)
            
            # TODO: 3. Calculate the error rate by comparing predictions to actual labels
            labels = np.asarray(y)
            incorret = predictions != labels
            error = w[incorret].sum()


            # TODO: 4. Calculate alpha (the weight of the classifier in the final model)
            safe_error = np.clip(error, 1e-12, 1 - 1e-12)
            alpha = float(0.5 * np.log((1 - safe_error) / safe_error))

            # TODO: 5. Update the sample weights to emphasize misclassified samples
            w *= np.exp(-alpha * labels * predictions)
            
            # Normalize weights so that they sum to one
            w /= np.sum(w)

            # Store the classifier and its weight
            clf.alpha = alpha
            self.clfs.append(clf)
            

    def predict(self, X):
        '''  
        Predict the label for each sample using the Adaboost ensemble.

        Args:
            X (pd.DataFrame): Data features for prediction, shape (n_samples, n_features).

        Returns:
            predict_labels (np.ndarray): Predicted labels, shape (n_samples,).
        '''

        # TODO: 1. Compute the predictions of each weak classifier
        predictions = [clf.predict(X) for clf in self.clfs]
        
        # TODO: 2. Compute the weighted sum of predictions from all classifiers
        scores = np.zeros(len(X), dtype=float)
        for clf, prediction in zip(self.clfs, predictions):
            scores += clf.alpha * prediction
        
        # TODO: 3. Determine the final label based on the sign of the weighted sum (if x>0 return 1, else return -1)
        predicted_labels = np.where(scores > 0, 1, -1)
        
        return predicted_labels
