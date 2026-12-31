import pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("diabetes.csv")
print(df.isna().sum())

X = df.drop("Outcome",axis=1)
y = df["Outcome"]

X_train, X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("depth  | trainacc  | testacc  |  situation")
print("-"* 45)
model = LogisticRegression()
model.fit(X_train,y_train)
print("accuracy model : ", accuracy_score(y_test,model.predict(X_test)))

# AND DECISIONTREECLASSIFIER CODE
for d in [1,2,3,4,5,8,9,None]:
    model = DecisionTreeClassifier(criterion="entropy",max_depth=d,random_state=42)
    model.fit(X_train,y_train)
    train_acc = accuracy_score(y_train,model.predict(X_train))
    test_acc = accuracy_score(y_test,model.predict(X_test))
    
    if train_acc <0.8 and test_acc <0.8:
        situation = "underfiting"
    elif train_acc - test_acc > 0.1:
        situation = "overfiting"
    else:
        situation = "good"    
        
    print(f"{str(d):5}   | {train_acc:.3f}   | {test_acc:.3f}   | {situation}")    
# RANDOM FOREST CLASSIFIER WITH CROSS VALIDATION
model= RandomForestClassifier(n_estimators=100,max_depth=3,random_state=42)
scor = cross_val_score(model,X,y,cv=5)

print("ACCURACY  MODEL  : " ,scor)
print("ACCURACY  MODEL  : " ,scor.mean())
print("ACCURACY  MODEL  : " ,scor.std())     
        
