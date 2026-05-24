import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, chi2

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


# -------------------- SELECT K BEST --------------------

def selectkbest(indep_X, dep_Y, k):
    
    test = SelectKBest(score_func=chi2, k=k)
    fit1 = test.fit(indep_X, dep_Y)

    selectk_features = fit1.transform(indep_X)

    return selectk_features


# -------------------- TRAIN TEST SPLIT + SCALING --------------------

def split_scalar(indep_X, dep_Y):

    X_train, X_test, y_train, y_test = train_test_split(
        indep_X,
        dep_Y,
        test_size=0.25,
        random_state=0
    )

    sc = StandardScaler()

    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    return X_train, X_test, y_train, y_test


# -------------------- COMMON PREDICTION FUNCTION --------------------

def cm_prediction(classifier, X_test, y_test):

    y_pred = classifier.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    Accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(y_test, y_pred)

    return classifier, Accuracy, report, X_test, y_test, cm


# -------------------- LOGISTIC REGRESSION --------------------

def logistic(X_train, y_train, X_test, y_test):

    classifier = LogisticRegression(random_state=0)

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- SVM LINEAR --------------------

def svm_linear(X_train, y_train, X_test, y_test):

    classifier = SVC(kernel='linear', random_state=0)

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- SVM NON LINEAR --------------------

def svm_NL(X_train, y_train, X_test, y_test):

    classifier = SVC(kernel='rbf', random_state=0)

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- KNN --------------------

def knn(X_train, y_train, X_test, y_test):

    classifier = KNeighborsClassifier(n_neighbors=5)

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- NAIVE BAYES --------------------

def Navie(X_train, y_train, X_test, y_test):

    classifier = GaussianNB()

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- DECISION TREE --------------------

def Decision(X_train, y_train, X_test, y_test):

    classifier = DecisionTreeClassifier(random_state=0)

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- RANDOM FOREST --------------------

def random(X_train, y_train, X_test, y_test):

    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=0
    )

    classifier.fit(X_train, y_train)

    return cm_prediction(classifier, X_test, y_test)


# -------------------- RESULT DATAFRAME --------------------

def selectk_Classification(
    acclog,
    accsvml,
    accsvmnl,
    accknn,
    accnav,
    accdes,
    accrf
):

    dataframe = pd.DataFrame(
        index=['ChiSquare'],
        columns=[
            'Logistic',
            'SVMl',
            'SVMnl',
            'KNN',
            'Navie',
            'Decision',
            'Random'
        ]
    )

    dataframe.loc['ChiSquare', 'Logistic'] = acclog[0]
    dataframe.loc['ChiSquare', 'SVMl'] = accsvml[0]
    dataframe.loc['ChiSquare', 'SVMnl'] = accsvmnl[0]
    dataframe.loc['ChiSquare', 'KNN'] = accknn[0]
    dataframe.loc['ChiSquare', 'Navie'] = accnav[0]
    dataframe.loc['ChiSquare', 'Decision'] = accdes[0]
    dataframe.loc['ChiSquare', 'Random'] = accrf[0]

    return dataframe


# -------------------- MAIN PROGRAM --------------------

dataset1 = pd.read_csv("Prep.csv")

df2 = pd.get_dummies(dataset1, drop_first=True)

indep_X = df2.drop('classification_yes', axis=1)

dep_Y = df2['classification_yes']


# FEATURE SELECTION
kbest = selectkbest(indep_X, dep_Y, 5)


# SPLIT + SCALE
X_train, X_test, y_train, y_test = split_scalar(kbest, dep_Y)


# ACCURACY LISTS
acclog = []
accsvml = []
accsvmnl = []
accknn = []
accnav = []
accdes = []
accrf = []


# LOGISTIC
classifier, Accuracy, report, X_test, y_test, cm = logistic(
    X_train, y_train, X_test, y_test
)

acclog.append(Accuracy)


# SVM LINEAR
classifier, Accuracy, report, X_test, y_test, cm = svm_linear(
    X_train, y_train, X_test, y_test
)

accsvml.append(Accuracy)


# SVM NON LINEAR
classifier, Accuracy, report, X_test, y_test, cm = svm_NL(
    X_train, y_train, X_test, y_test
)

accsvmnl.append(Accuracy)


# KNN
classifier, Accuracy, report, X_test, y_test, cm = knn(
    X_train, y_train, X_test, y_test
)

accknn.append(Accuracy)


# NAIVE BAYES
classifier, Accuracy, report, X_test, y_test, cm = Navie(
    X_train, y_train, X_test, y_test
)

accnav.append(Accuracy)


# DECISION TREE
classifier, Accuracy, report, X_test, y_test, cm = Decision(
    X_train, y_train, X_test, y_test
)

accdes.append(Accuracy)


# RANDOM FOREST
classifier, Accuracy, report, X_test, y_test, cm = random(
    X_train, y_train, X_test, y_test
)

accrf.append(Accuracy)


# FINAL RESULT
result = selectk_Classification(
    acclog,
    accsvml,
    accsvmnl,
    accknn,
    accnav,
    accdes,
    accrf
)

print(result)