import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.formula.api as smf


df = pd.read_csv('/Users/dxnny/Downloads/D600/Task 2/D600 Task 2 Dataset 1 Housing Information.csv')
pd.set_option('display.max_columns', None)
print(df.head())

#Descriptive statistics
print(f"\nDescriptive Statistics for variables")
columns = ['SquareFootage','BackyardSpace','DistanceToCityCenter','RenovationQuality','TransportAccess','Garage','IsLuxury']
for col in columns:
    print(f"{col}")

    count = df[col].count()
    print(f" Count: {count}")
    #numerical variables
    if pd.api.types.is_numeric_dtype(df[col]):
        mean = df[col].mean()
        mode = df[col].mode()[0]
        minimum = df[col].min()
        maximum = df[col].max()
        range = maximum - minimum

        print(f" Mean : {mean:.2f}")
        print(f" Mode: {mode}")
        print(f" Min: {minimum:.2f}")
        print(f" Max: {maximum:.2f}")
        print(f" Range: {range:.2f}")

    #Categorical variables
    else:
        mode = df[col].mode()[0]
        rel_freq = df[col].value_counts(normalize = True)
        print(f" Mode: {mode}")
        print(f" Relative Freq : {rel_freq.sort_values(ascending = False)}")

#Univariate visualizations
    #Numerical variable
        #Square footage
sns.histplot(data=df, x='SquareFootage', bins=15, color='lightgreen')

plt.title('Frequency of Square Footage')
plt.xlabel('Square Footage')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

        #Backyard space
sns.histplot(data=df, x='BackyardSpace', bins=15, color='purple')

plt.title('Frequency of Backyard Space')
plt.xlabel('Backyard Space')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

        #Distance to city center
sns.histplot(data=df, x='DistanceToCityCenter', bins=15, color='skyblue')

plt.title('Frequency of Distance To City Center')
plt.xlabel('DistanceToCityCenter')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

        #Transport access
sns.histplot(data=df, x='TransportAccess', bins=15, color='gold')

plt.title('Frequency of Transport Access')
plt.xlabel('TransportAccess')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

        #Renovation quality
sns.histplot(data=df, x='RenovationQuality', bins=15, color='darkgreen')

plt.title('Frequency of Renovation Quality')
plt.xlabel('RenovationQuality')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

    #Categorical variable
        #Garage
ax = sns.countplot(data=df, x='Garage', color='teal')

for p in ax.patches:
    h = p.get_height()
    ax.annotate(f'{h:.0f}',
                (p.get_x() + p.get_width() / 2, h),
                ha='center', va='bottom')

plt.title('Frequency of Garage')
plt.xlabel('Garage')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

        #Is Luxury
ax = sns.countplot(data=df, x='IsLuxury', color='skyblue')

for p in ax.patches:
    h = p.get_height()
    ax.annotate(f'{h:.0f}',
                (p.get_x() + p.get_width() / 2, h),
                ha='center', va='bottom')

plt.title('Frequency of Luxury or Non-luxury Houses')
plt.xlabel('IsLuxury')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#Bivariate visualizations
    #Categorical variable
        #Garage vs Is Luxury
ct = pd.crosstab(df['Garage'], df['IsLuxury'])
ax = ct.plot(kind='barh', stacked=True, figsize=(10, 5), colormap='Pastel1')

for bar in ax.patches:
    w = bar.get_width()
    h = bar.get_height()
    if w > 0:
        x = bar.get_x() + w/2
        y = bar.get_y() + h/2
        ax.text(x, y, f'{int(w)}', ha='center', va='center')

plt.title('Number of Luxury or Non-luxury Houses with Garage')
plt.xlabel('Count')
plt.ylabel('Garage')
plt.legend(title='Luxury')
plt.tight_layout()
plt.show()

    #Quantitative variable with categorical variable
        #Square footage vs Is Luxury
plt.figure(figsize=(8, 6))
sns.boxplot(df, x='IsLuxury', y='SquareFootage', color='teal')

plt.title('Comparison of Square Footage Between Luxury and Non-luxury Houses', wrap=True)
plt.xlabel('Is Luxury')
plt.ylabel('Square Footage')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
        #Backyard space vs Is Luxury
plt.figure(figsize=(8, 6))
sns.boxplot(df, x='IsLuxury', y='BackyardSpace', color='red')

plt.title('Comparison of Backyard Space Between Luxury and Non-luxury Houses', wrap=True)
plt.xlabel('Is Luxury')
plt.ylabel('Square Footage')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

        #Distance to city center vs Is Luxury
sns.boxplot(df, x='IsLuxury', y='DistanceToCityCenter', color='skyblue')

plt.title('Comparison of Distance to City Center Between Luxury and Non-luxury Houses', wrap=True)
plt.xlabel('Is Luxury')
plt.ylabel('Square Footage')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

        #Transport access vs Is Luxury
plt.figure(figsize=(8, 6))
sns.boxplot(df, x='IsLuxury', y='SquareFootage', color='crimson')

plt.title('Comparison of Transport Access Between Luxury and Non-luxury Houses', wrap=True)
plt.xlabel('Is Luxury')
plt.ylabel('Square Footage')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

        #Renovation quality vs Is Luxury
plt.figure(figsize=(8, 6))
sns.boxplot(df, x='IsLuxury', y='SquareFootage', color='purple')

plt.title('Comparison of Renovation Quality Between Luxury and Non-luxury Houses', wrap=True)
plt.xlabel('Is Luxury')
plt.ylabel('Square Footage')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


#Split data set into training dataset and testing dataset
explanatory = ['SquareFootage', 'BackyardSpace', 'DistanceToCityCenter', 'RenovationQuality', 'TransportAccess', 'Garage']
response = 'IsLuxury'

model_df = df[explanatory + [response]].copy()
#encode bool variable
model_df.loc[:, 'Garage'] = model_df['Garage'].map({'Yes': 1, 'No': 0})
model_df = model_df.apply(pd.to_numeric, errors='coerce')

train_df, test_df = train_test_split(model_df, test_size=0.2, random_state=42)
train_df.to_csv('/Users/dxnny/Downloads/D600/Task 2/training_data.csv', index=False)
test_df.to_csv('/Users/dxnny/Downloads/D600/Task 2/test_data.csv', index=False)

#logistic regression analysis on training dataset with backward stepwise elimination
X = train_df[explanatory]
y = train_df[response]

#optimization with backward stepwise elimination
def bse(X, y, significance_level=0.05):
    X = sm.add_constant(X)
    variables = X.columns.tolist()

    while True:
        model = sm.Logit(y, X[variables]).fit(disp=0)
        p_values = model.pvalues.drop('const', errors='ignore')
        max_pval = p_values.max()
        if max_pval > significance_level:
            worst_pred = p_values.idxmax()
            variables.remove(worst_pred)
        else:
            break
    return model, variables

model, final_vars = bse(X, y)
print(model.summary())

#calculating AIC and BIC
if 'const' in final_vars:
    final_vars.remove('const')

X_opt = X[final_vars]
X_opt = sm.add_constant(X_opt)

result = sm.Logit(y, X_opt).fit()

AIC = result.aic
BIC = result.bic
pseudo_R2 = result.prsquared
coef = result.params
p_val = result.pvalues

print(f"AIC: {AIC}")
print(f"BIC: {BIC}")
print(f"Pseudo R2: {pseudo_R2:.6f}")
print("\nCoefficient Estimates:")
print(coef)
print("\nP-values:")
print(p_val)

#calculating regression equation for training dataset
intercept = result.params['const']
coefficients = result.params.drop('const')

print("Logistic Regression Equation:")
eq = f"logit(p) = {intercept:.4f}"
for var, coef in coefficients.items():
    eq += f" + ({coef:.4f} * {var})"
print(eq)

#getting confusion matrix and accuracy score
y_pred_prob = result.predict(X_opt)
y_pred = (y_pred_prob >= 0.5).astype(int)

cm = confusion_matrix(y, y_pred)
acc = accuracy_score(y, y_pred)
print("confusion_matrix:")
print(cm)
print(f"accuracy:{acc:.6f}")

#checking assumptions
def check_assump(train_df, final_vars, response, result):
    print("Checking assumptions for logistic regression:\n")

    #1. Linearity check with Box-Tidwell test
    print("1. Linearity of continuous predictors in logit using Box-Tidewell Test:")
    cont_vars = train_df[final_vars].select_dtypes(include=[np.number]).columns.tolist()
    cont_vars = [v for v in cont_vars if v != 'const']

    df_bt = train_df.copy()
    df_bt = df_bt.dropna()
    df_bt = df_bt.loc[:, df_bt.var() > 0]

    for var in cont_vars:
        df_bt[f'{var}_log'] = np.log(df_bt[var].replace(0, 0.0001))
        df_bt[f'{var}_interaction'] = df_bt[var] * df_bt[f'{var}_log']

        formula = f"{response} ~ {' + '.join(final_vars)} + {var}_interaction"
        try:
            model_bt = smf.logit(formula, data=df_bt).fit(disp=0)
            p_val = model_bt.pvalues.get(f'{var}_interaction', None)
            interpretation = "linear" if p_val is not None and p_val > 0.05 else "no linearity"
            print(f" {var}: interaction p-val = {p_val:.6f} interpretation = {interpretation}")
        except np.linalg.LinAlgError:
            print(f" {var}: singular matrix error - skipping")

    print("\n2. Multicollinearity via VIF")
    range = __builtins__.range
    X = sm.add_constant(train_df[final_vars])
    vif_data = pd.DataFrame()
    vif_data["predictor"] = X.columns
    vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    for _, row in vif_data.iterrows():
        if row["predictor"] == 'const':
            continue
        vif_level = "Low or no multicollinearity" if row["VIF"] < 5 else "High multicollinearity"
        print(f" {row['predictor']}: {vif_level} VIF = {row['VIF']:.6f}")

    print("\n3. Independence of Observations:")
    print(f" Random scatter indicates independence; Patterns or waves indicate autocorrelation")
    plt.plot(result.resid_pearson)
    plt.title("Residuals in Sequence")
    plt.xlabel("Observation Order")
    plt.ylabel("Pearson Residual")
    plt.show()

    print("\n4. Sample Size:")
    n = result.nobs
    k = len(final_vars)
    print(f" Num of observations (n) = {n}")
    print(f" Num of predictors (k) = {k}")


check_assump(train_df, final_vars, response, result)

#running optimized regression analysis on test data set
optimized_explanatory = ['SquareFootage', 'DistanceToCityCenter', 'RenovationQuality', 'TransportAccess']
X_train = sm.add_constant(train_df[optimized_explanatory])
y_train = train_df[response]

X_test = sm.add_constant(test_df[optimized_explanatory])
y_test = test_df[response]

y_pred_prob = result.predict(X_test)
y_pred = (y_pred_prob >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
acc_s = accuracy_score(y_test, y_pred)

print("confusion_matrix:")
print(cm)

print(f"accuracy:{acc_s:.6f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

