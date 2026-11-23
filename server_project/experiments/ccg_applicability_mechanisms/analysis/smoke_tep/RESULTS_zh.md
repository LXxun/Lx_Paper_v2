# CCG适用条件与误差来源：探索性机制分析

本报告复用冻结诊断器、参考模型和已查看队列。共享状态对照固定输入与候选；不同队列不相互计算提升。
总体指标在状态内对合法候选等权、来源内对所选预算等权，再对类别等权。液压四任务均值用同一代理组抽样；SCM三机制等权，clean/perturbed共享来源抽样。
分层结果是条件关联；OOF/部署、外层权重、κ与参考子库对照是相应单因素评分替换，不自动推及完整读取轨迹。

|数据|状态|来源|聚类|类别|目标|
|---|---:|---:|---:|---:|---|
|tep_development|1668|278|278|28|realized_gain|

## 总体与低预算主要机制对照

差值始终是左方法减右方法。MSE为nats²；收益/SCM regret为nats；即时诊断变化为百分点。Posterior separation无收益量纲，不计算其候选MSE。
|数据/范围|比较|指标|差值|配对95%区间|有效重采样|
|---|---|---|---:|---|---:|
|tep_development/all_states|ccg−global|candidate_mse|-0.000358918819|[-0.00077628206, 5.40767935e-05]|2000|
|tep_development/all_states|ccg−global|level_error_squared|-0.00013369321|[-0.000353650023, 0.000107924366]|2000|
|tep_development/all_states|ccg−global|centered_error_mse|-0.000225225609|[-0.000529309513, 6.68995536e-05]|2000|
|tep_development/all_states|ccg−global|selected_gain|-0.00578783443|[-0.0179852932, 0.00577838153]|2000|
|tep_development/all_states|ccg−global|selected_accuracy_delta_pp|-0.0397403522|[-0.465238052, 0.363220113]|2000|
|tep_development/all_states|ccg−knn|candidate_mse|-34.9878269|[-40.2324816, -30.0928514]|2000|
|tep_development/all_states|ccg−knn|level_error_squared|-23.0057627|[-25.8594266, -20.4411081]|2000|
|tep_development/all_states|ccg−knn|centered_error_mse|-11.9820642|[-14.3734935, -9.60795754]|2000|
|tep_development/all_states|ccg−knn|selected_gain|0.0321055195|[-0.00161044574, 0.0635772766]|2000|
|tep_development/all_states|ccg−knn|selected_accuracy_delta_pp|0.962100069|[-0.174860523, 2.12294319]|2000|
|tep_development/all_states|ccg−eig|candidate_mse|-0.00162784829|[-0.00251437717, -0.000747105769]|2000|
|tep_development/all_states|ccg−eig|level_error_squared|-0.000629592088|[-0.0010878784, -0.000131744629]|2000|
|tep_development/all_states|ccg−eig|centered_error_mse|-0.000998256197|[-0.00170685866, -0.00028533816]|2000|
|tep_development/all_states|ccg−eig|selected_gain|0.00781291222|[-0.0197396714, 0.0352934154]|2000|
|tep_development/all_states|ccg−eig|selected_accuracy_delta_pp|0.201053906|[-0.81222729, 1.23744138]|2000|
|tep_development/all_states|ccg−separation|selected_gain|0.0634197444|[0.0129084972, 0.112795475]|2000|
|tep_development/all_states|ccg−separation|selected_accuracy_delta_pp|1.45214904|[0.0720971737, 2.84327932]|2000|
|tep_development/all_states|ccg_deploy−ccg|candidate_mse|0.00151260437|[0.000835387641, 0.00218186258]|2000|
|tep_development/all_states|ccg_deploy−ccg|level_error_squared|0.00113336714|[0.000540651531, 0.00174716738]|2000|
|tep_development/all_states|ccg_deploy−ccg|centered_error_mse|0.000379237222|[8.16662638e-05, 0.000687759689]|2000|
|tep_development/all_states|ccg_deploy−ccg|selected_gain|-0.00741587628|[-0.0291427026, 0.0132573899]|2000|
|tep_development/all_states|ccg_deploy−ccg|selected_accuracy_delta_pp|-0.356799285|[-1.16906415, 0.487244898]|2000|
|tep_development/all_states|global_deploy−global|candidate_mse|0.00180951068|[0.001064172, 0.00256087795]|2000|
|tep_development/all_states|global_deploy−global|level_error_squared|0.00140257029|[0.000800955623, 0.00203105426]|2000|
|tep_development/all_states|global_deploy−global|centered_error_mse|0.000406940397|[8.45293742e-05, 0.000736169482]|2000|
|tep_development/all_states|global_deploy−global|selected_gain|-0.0208166789|[-0.0420080834, -0.000114276541]|2000|
|tep_development/all_states|global_deploy−global|selected_accuracy_delta_pp|-0.426065337|[-1.21417926, 0.356779547]|2000|
|tep_development/all_states|ccg_outer_r−ccg|candidate_mse|35.3356852|[30.2830952, 40.6787605]|2000|
|tep_development/all_states|ccg_outer_r−ccg|level_error_squared|23.4290365|[20.7918618, 26.3805092]|2000|
|tep_development/all_states|ccg_outer_r−ccg|centered_error_mse|11.9066487|[9.53819348, 14.2712479]|2000|
|tep_development/all_states|ccg_outer_r−ccg|selected_gain|-0.027381528|[-0.0501267149, -0.00370599578]|2000|
|tep_development/all_states|ccg_outer_r−ccg|selected_accuracy_delta_pp|-0.884059723|[-1.85449252, -0.00721195141]|2000|
|tep_development/all_states|ccg_deploy_outer_r−ccg_deploy|candidate_mse|35.3747881|[30.2762589, 40.7624155]|2000|
|tep_development/all_states|ccg_deploy_outer_r−ccg_deploy|level_error_squared|23.3836335|[20.7323796, 26.3390955]|2000|
|tep_development/all_states|ccg_deploy_outer_r−ccg_deploy|centered_error_mse|11.9911546|[9.58972168, 14.3964481]|2000|
|tep_development/all_states|ccg_deploy_outer_r−ccg_deploy|selected_gain|-0.0234624986|[-0.0422437045, -0.00340866771]|2000|
|tep_development/all_states|ccg_deploy_outer_r−ccg_deploy|selected_accuracy_delta_pp|-0.706390171|[-1.61769282, 0.21580763]|2000|
|tep_development/all_states|ccg−ccg_k0|candidate_mse|-3.27352162e-05|[-0.000478181268, 0.000417398522]|2000|
|tep_development/all_states|ccg−ccg_k0|level_error_squared|-6.1381593e-06|[-0.000194769586, 0.000166973129]|2000|
|tep_development/all_states|ccg−ccg_k0|centered_error_mse|-2.65970569e-05|[-0.000355620075, 0.000315640787]|2000|
|tep_development/all_states|ccg−ccg_k0|selected_gain|0.00218374083|[-0.00372002178, 0.00842821401]|2000|
|tep_development/all_states|ccg−ccg_k0|selected_accuracy_delta_pp|0.173589638|[-0.0487012987, 0.436525115]|2000|
|tep_development/decision_t_lt_16|ccg−global|candidate_mse|-0.000358918819|[-0.00077628206, 5.40767935e-05]|2000|
|tep_development/decision_t_lt_16|ccg−global|level_error_squared|-0.00013369321|[-0.000353650023, 0.000107924366]|2000|
|tep_development/decision_t_lt_16|ccg−global|centered_error_mse|-0.000225225609|[-0.000529309513, 6.68995536e-05]|2000|
|tep_development/decision_t_lt_16|ccg−global|selected_gain|-0.00578783443|[-0.0179852932, 0.00577838153]|2000|
|tep_development/decision_t_lt_16|ccg−global|selected_accuracy_delta_pp|-0.0397403522|[-0.465238052, 0.363220113]|2000|
|tep_development/decision_t_lt_16|ccg−knn|candidate_mse|-34.9878269|[-40.2324816, -30.0928514]|2000|
|tep_development/decision_t_lt_16|ccg−knn|level_error_squared|-23.0057627|[-25.8594266, -20.4411081]|2000|
|tep_development/decision_t_lt_16|ccg−knn|centered_error_mse|-11.9820642|[-14.3734935, -9.60795754]|2000|
|tep_development/decision_t_lt_16|ccg−knn|selected_gain|0.0321055195|[-0.00161044574, 0.0635772766]|2000|
|tep_development/decision_t_lt_16|ccg−knn|selected_accuracy_delta_pp|0.962100069|[-0.174860523, 2.12294319]|2000|
|tep_development/decision_t_lt_16|ccg−eig|candidate_mse|-0.00162784829|[-0.00251437717, -0.000747105769]|2000|
|tep_development/decision_t_lt_16|ccg−eig|level_error_squared|-0.000629592088|[-0.0010878784, -0.000131744629]|2000|
|tep_development/decision_t_lt_16|ccg−eig|centered_error_mse|-0.000998256197|[-0.00170685866, -0.00028533816]|2000|
|tep_development/decision_t_lt_16|ccg−eig|selected_gain|0.00781291222|[-0.0197396714, 0.0352934154]|2000|
|tep_development/decision_t_lt_16|ccg−eig|selected_accuracy_delta_pp|0.201053906|[-0.81222729, 1.23744138]|2000|
|tep_development/decision_t_lt_16|ccg−separation|selected_gain|0.0634197444|[0.0129084972, 0.112795475]|2000|
|tep_development/decision_t_lt_16|ccg−separation|selected_accuracy_delta_pp|1.45214904|[0.0720971737, 2.84327932]|2000|
|tep_development/decision_t_lt_16|ccg_deploy−ccg|candidate_mse|0.00151260437|[0.000835387641, 0.00218186258]|2000|
|tep_development/decision_t_lt_16|ccg_deploy−ccg|level_error_squared|0.00113336714|[0.000540651531, 0.00174716738]|2000|
|tep_development/decision_t_lt_16|ccg_deploy−ccg|centered_error_mse|0.000379237222|[8.16662638e-05, 0.000687759689]|2000|
|tep_development/decision_t_lt_16|ccg_deploy−ccg|selected_gain|-0.00741587628|[-0.0291427026, 0.0132573899]|2000|
|tep_development/decision_t_lt_16|ccg_deploy−ccg|selected_accuracy_delta_pp|-0.356799285|[-1.16906415, 0.487244898]|2000|
|tep_development/decision_t_lt_16|global_deploy−global|candidate_mse|0.00180951068|[0.001064172, 0.00256087795]|2000|
|tep_development/decision_t_lt_16|global_deploy−global|level_error_squared|0.00140257029|[0.000800955623, 0.00203105426]|2000|
|tep_development/decision_t_lt_16|global_deploy−global|centered_error_mse|0.000406940397|[8.45293742e-05, 0.000736169482]|2000|
|tep_development/decision_t_lt_16|global_deploy−global|selected_gain|-0.0208166789|[-0.0420080834, -0.000114276541]|2000|
|tep_development/decision_t_lt_16|global_deploy−global|selected_accuracy_delta_pp|-0.426065337|[-1.21417926, 0.356779547]|2000|
|tep_development/decision_t_lt_16|ccg_outer_r−ccg|candidate_mse|35.3356852|[30.2830952, 40.6787605]|2000|
|tep_development/decision_t_lt_16|ccg_outer_r−ccg|level_error_squared|23.4290365|[20.7918618, 26.3805092]|2000|
|tep_development/decision_t_lt_16|ccg_outer_r−ccg|centered_error_mse|11.9066487|[9.53819348, 14.2712479]|2000|
|tep_development/decision_t_lt_16|ccg_outer_r−ccg|selected_gain|-0.027381528|[-0.0501267149, -0.00370599578]|2000|
|tep_development/decision_t_lt_16|ccg_outer_r−ccg|selected_accuracy_delta_pp|-0.884059723|[-1.85449252, -0.00721195141]|2000|
|tep_development/decision_t_lt_16|ccg_deploy_outer_r−ccg_deploy|candidate_mse|35.3747881|[30.2762589, 40.7624155]|2000|
|tep_development/decision_t_lt_16|ccg_deploy_outer_r−ccg_deploy|level_error_squared|23.3836335|[20.7323796, 26.3390955]|2000|
|tep_development/decision_t_lt_16|ccg_deploy_outer_r−ccg_deploy|centered_error_mse|11.9911546|[9.58972168, 14.3964481]|2000|
|tep_development/decision_t_lt_16|ccg_deploy_outer_r−ccg_deploy|selected_gain|-0.0234624986|[-0.0422437045, -0.00340866771]|2000|
|tep_development/decision_t_lt_16|ccg_deploy_outer_r−ccg_deploy|selected_accuracy_delta_pp|-0.706390171|[-1.61769282, 0.21580763]|2000|
|tep_development/decision_t_lt_16|ccg−ccg_k0|candidate_mse|-3.27352162e-05|[-0.000478181268, 0.000417398522]|2000|
|tep_development/decision_t_lt_16|ccg−ccg_k0|level_error_squared|-6.1381593e-06|[-0.000194769586, 0.000166973129]|2000|
|tep_development/decision_t_lt_16|ccg−ccg_k0|centered_error_mse|-2.65970569e-05|[-0.000355620075, 0.000315640787]|2000|
|tep_development/decision_t_lt_16|ccg−ccg_k0|selected_gain|0.00218374083|[-0.00372002178, 0.00842821401]|2000|
|tep_development/decision_t_lt_16|ccg−ccg_k0|selected_accuracy_delta_pp|0.173589638|[-0.0487012987, 0.436525115]|2000|

## 分层与误差解释口径

- ESS按收缩前classwise ESS经当前q加权，固定分层<8、[8,40)、≥40；同时报告q落在ESS<8类别上的概率质量。
- q置信度固定区间[0,.5)、[.5,.8)、[.8,.95)、[.95,1]；正确/错误是事后解释标签，不是推理输入。
- Mahalanobis分层按真实类条件候选创新的维度归一化平方距离在合法候选上的均值；0.5/2阈值固定。它检验生成匹配线索，不能单凭max(q)断言诊断可靠。
- 分层按所出现类别均衡；抽样中若某个原分层类别缺失，该重复记NaN。空层和小层的来源/聚类数见stratum_coverage.csv，区间有效次数完整保留。
- candidate_mse = level_error_squared + centered_error_mse逐状态精确验证；前者是共同水平偏差平方，后者是去中心化后的候选误差，不等同排序损失。
- SCM报告条件oracle regret；TEP/液压报告所选候选实际收益与即时BAC变化，不称oracle regret。SCM微小差值须结合原oracle数值精度，不由bootstrap单独认定可靠改善。

所有分层的原始点估计和配对区间见metrics.csv、paired_comparisons.csv；诊断匹配、ESS、q与kNN分歧见state_diagnostics.csv。

## 参考支持量

各子库种子的策略独立评分；均值是种子指标平均，不是把候选分数集成后选择。固定诊断器仍利用原完整训练数据，因此这里只讨论参考检索支持量。
精确恒等式mean_r(g_r−Δ)²=(mean_r g_r−Δ)²+Var_r(g_r)已逐状态验证。Var使用ddof=0，表征参考子库随机性；另一项仍含实际结果噪声，不能称纯估计偏差。
每seed结果见support_each_seed.csv，均值/SD见support_mean_sd.csv，相对完整库差值见support_paired_comparisons.csv，误差恒等式各项见support_variance_decomposition.csv。

## 可复算产物

- 每数据集analysis_arrays.npz保存来源身份、类别、代理组、所有配对来源抽样计数、分层后的逐来源指标和来源可用掩码。
- Hydraulic代理组抽样单独保存；四任务共用同一抽样。支持子库逐来源指标单独保存，数值均为float64。
- summary.json记录输入SHA、口径、数据覆盖和耗时；原数据、模型与已有论文未由此脚本修改。
