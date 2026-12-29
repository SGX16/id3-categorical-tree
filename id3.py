import numpy as np
import pandas as pd
from math import log


class Node:
    def __init__(self, root=True, label=None, feature_name=None, feature=None):
        self.root = root
        self.label = label
        self.feature_name = feature_name
        self.feature = feature
        self.tree = {}

    def add_node(self, val, node):
        self.tree[val] = node

    def __repr__(self):
        return "{}".format(
            {"label": self.label, "feature": self.feature_name, "tree": self.tree}
        )


class DTree:
    def __init__(self, epsilon=0.1):
        self.epsilon = epsilon
        self._tree = None

    @staticmethod
    def calc_ent(datasets):
        data_length = len(datasets)
        label_count = {}
        for i in range(data_length):
            label = datasets[i][-1]
            if label not in label_count:
                label_count[label] = 0
            label_count[label] += 1
        ent = -sum(
            [
                (count / data_length) * log(count / data_length, 2)
                for count in label_count.values()
            ]
        )
        return ent

    def cond_ent(self, datasets, axis=0):
        data_length = len(datasets)
        feature_sets = {}
        for i in range(data_length):
            feature = datasets[i][axis]
            if feature not in feature_sets:
                feature_sets[feature] = []
            feature_sets[feature].append(datasets[i])
        cond_ent = sum(
            [(len(p) / data_length) * self.calc_ent(p) for p in feature_sets.values()]
        )
        return cond_ent

    @staticmethod
    def info_gain(ent, cond_ent):
        return ent - cond_ent

    def info_gain_train(self, datasets):
        count = len(datasets[0]) - 1
        ent = self.calc_ent(datasets)
        best_feature = []
        for c in range(count):
            c_info_gain = self.info_gain(ent, self.cond_ent(datasets, axis=c))
            best_feature.append((c, c_info_gain))
        best_ = max(best_feature, key=lambda x: x[-1])
        return best_

    def train(self, train_data):
        y_train, features = train_data.iloc[:, -1], train_data.columns[:-1]
        if len(set(y_train)) == 1:
            return Node(root=True, label=y_train.iloc[0])
        if len(features) == 0:
            return Node(root=True, label=y_train.value_counts().idxmax())
        max_feature, max_info_gain = self.info_gain_train(
            train_data.to_numpy(dtype=object)
        )
        max_feature_name = features[max_feature]
        if max_info_gain < self.epsilon:
            return Node(root=True, label=y_train.value_counts().idxmax())
        node_tree = Node(
            root=False,
            label=y_train.value_counts().idxmax(),
            feature_name=max_feature_name,
            feature=max_feature,
        )
        for f in train_data[max_feature_name].unique():
            sub_train_df = train_data.loc[train_data[max_feature_name] == f].drop(
                [max_feature_name], axis=1
            )
            sub_tree = self.train(sub_train_df)
            node_tree.add_node(f, sub_tree)
        return node_tree

    def fit(self, train_data):
        if (
            train_data.empty
            or not train_data.columns.is_unique
            or train_data.isna().any().any()
        ):
            raise ValueError(
                "Expected a non-empty table with unique columns and no missing values"
            )
        self._tree = self.train(train_data)
        return self._tree

    def predict(self, x, tree=None):
        tree = self._tree if tree is None else tree
        if tree is None:
            raise ValueError("Call fit first")
        if tree.root:
            return tree.label
        child = tree.tree.get(x[tree.feature_name])
        return tree.label if child is None else self.predict(x, child)


def sample():
    return pd.DataFrame(
        [
            ("sun", "light", "outdoor"),
            ("sun", "strong", "indoor"),
            ("rain", "light", "indoor"),
            ("rain", "strong", "indoor"),
            ("cloud", "light", "outdoor"),
            ("cloud", "strong", "outdoor"),
        ],
        columns=["sky", "wind", "plan"],
    )


if __name__ == "__main__":
    model = DTree()
    print(model.fit(sample()))
    print(model.predict({"sky": "sun", "wind": "light"}))
