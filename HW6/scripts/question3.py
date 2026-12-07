import pandas as pd
import numpy as np
import sklearn.linear_model as lm
from sklearn.model_selection import KFold
from sklearn import metrics
import matplotlib.pyplot as plt


traindf = pd.read_csv('../data/EtchTrain.csv')
testdf = pd.read_csv('../data/EtchTest.csv')

X_train = traindf.iloc[:, :-1]
y_train = traindf.iloc[:, -1]
X_test = testdf.iloc[:, :-1]
y_test = testdf.iloc[:, -1]

# 5-fold Cross Validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)


#0. OLS Baseline
print("=== OLS Baseline ===")
ols = lm.LinearRegression().fit(X_train, y_train)
ols_coef = pd.DataFrame(ols.coef_.T, index = X_train.columns, columns=['OLS Coefficient'])
ols_pred = ols.predict(X_test)
ols_mse = metrics.mean_squared_error(y_test, ols_pred)
print(ols_coef)
print("OLS Test MSE:", ols_mse)


#1. Ridge Regression
print("=== Ridge Regression ===")
lam_grid = np.logspace(-3, 4, 100) # 10^-3 ... 10^4
ridge_model = lm.RidgeCV(alphas = lam_grid, cv = cv, scoring = "neg_mean_squared_error").fit(X_train, y_train)
ridge_coef = pd.DataFrame(ridge_model.coef_.T, index = X_train.columns, columns=['Ridge Coefficient'])
ridge_pred = ridge_model.predict(X_test)
ridge_mse = metrics.mean_squared_error(y_test, ridge_pred)
ridge_lam = ridge_model.alpha_
print("Ridge selected lambda:", ridge_lam)
print(ridge_coef)
print("Ridge Test MSE:", ridge_mse)


#2. Lasso Regression
print("=== Lasso Regression ===")
# Grid ssearch: λ_max = ‖Xᵀy‖_∞ / n
lam_max = np.max(np.abs(X_train.T @ y_train))/len(y_train)
lam_grid = np.logspace(-3, np.log10(lam_max), 100)

lasso_model = lm.LassoCV(alphas = lam_grid, cv = cv).fit(X_train, y_train)
lasso_coef = pd.DataFrame(lasso_model.coef_.T, index = X_train.columns, columns=['Lasso Coefficient'])
lasso_pred = lasso_model.predict(X_test)
lasso_mse = metrics.mean_squared_error(y_test, lasso_pred)
lasso_lam = lasso_model.alpha_
print("Lasso selected lambda:", lasso_lam)
print(lasso_coef)
print("Lasso Test MSE:", lasso_mse)

# Lasso Cross-Validation Curve
lambdas = lasso_model.alphas_
mse_path = lasso_model.mse_path_.mean(axis = 1)
se = np.std(lasso_model.mse_path_, axis=1, ddof=1) / np.sqrt(5)

plt.errorbar(lambdas, mse_path, yerr=se, fmt = ',-', capsize=2, ecolor = "lightgray", elinewidth=1)
plt.axvline(x = lasso_lam, color = 'r', linestyle = '--', label = rf"$\lambda_{{best}}$: {lasso_lam:.3f}")
plt.xscale('log')
plt.xlabel('Lambda (log scale)')
plt.ylabel('MSE')
plt.legend()
plt.title('Lasso Regression Cross-Validation Curve')
plt.savefig('../outputs/lasso_cv_curve.png')
plt.close()

# Lasso Regularization Path 
lam_path, coef_path, _ = lm.lasso_path(X_train - X_train.mean(), y_train - y_train.mean(), alphas = lam_grid)

for j in range(len(coef_path)):
    plt.plot(lam_path, coef_path[j, :])
plt.axvline(x = lasso_lam, color = 'r', linestyle = '--', label = rf"$\lambda_{{best}}$: {lasso_lam:.3f}")
plt.xscale('log')
plt.gca().invert_xaxis() 
plt.xlabel('Lambda (log scale)')
plt.ylabel('Coefficients')
plt.legend()
plt.title('Lasso Regression Regularization Path')
plt.savefig('../outputs/lasso_regularization_path.png')
plt.close()


#3. Adative Lasso Regression
print("=== Adaptive Lasso Regression ===")
beta_j = ridge_model.coef_  # initial estimate β̃ from ridge (1-D array, 25 values)

gamma_grid = [0.5, 1, 2]
results = {}
for gamma in gamma_grid:
    # θⱼ = ŵⱼ βⱼ --> βⱼ = θⱼ / ŵⱼ = sⱼ θⱼ
    s_j = np.abs(beta_j)**gamma
    # rescale X: X̃ⱼ = Xⱼ / ŵⱼ = sⱼ Xⱼ
    X_tilde_train = X_train * s_j
    l_model = lm.LassoCV(cv=cv, alphas=100).fit(X_tilde_train, y_train)
    l_coef = l_model.coef_
    l_lam = l_model.alpha_
    l_mse = np.min(l_model.mse_path_.mean(axis=1))

    results[gamma] = {"coef":l_coef, "lambda":l_lam, "mse":l_mse, "s_j": s_j, "model": l_model}

best_gamma = min(results, key=lambda x: results[x]['mse'])

print("Best gamma:", best_gamma, "Best lambda:", results[best_gamma]['lambda'])
print("Best CV mse:", results[best_gamma]['mse'])
best_s_j = results[best_gamma]['s_j']
best_model = results[best_gamma]['model']

beta_A_lasso = best_s_j *  results[best_gamma]['coef']
print(pd.DataFrame(beta_A_lasso, index = X_train.columns, columns=['Adaptive Lasso Coefficient']))

X_test_tilde = X_test * best_s_j
y_pred_A_lasso = best_model.predict(X_test_tilde)

A_lasso_mse = metrics.mean_squared_error(y_test, y_pred_A_lasso)
print("Adaptive Lasso Test MSE:", A_lasso_mse)


# 4. Elastic Net   
print("=== Elastic Net Regression ===") 
l1_ratio = [.1, .3, .5, .7, .9, .95, .99, 1]

elastic_net_model = lm.ElasticNetCV(l1_ratio = l1_ratio, cv = cv).fit(X_train, y_train)
elastic_net_coef = pd.DataFrame(elastic_net_model.coef_.T, index = X_train.columns, columns=['Elastic Net Coefficient'])
elastic_net_coef_lambda = elastic_net_model.alpha_
elastic_net_pred = elastic_net_model.predict(X_test)
elastic_net_mse = metrics.mean_squared_error(y_test, elastic_net_pred)
elastic_net_l1_ratio = elastic_net_model.l1_ratio_
print("Elastic Net selected lambda:", elastic_net_coef_lambda)
print("Elastic Net selected l1_ratio:", elastic_net_l1_ratio)
print(elastic_net_coef)
print("Elastic Net Test MSE:", elastic_net_mse)

