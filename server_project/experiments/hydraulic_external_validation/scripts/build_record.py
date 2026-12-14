"""Build the research handover from saved server results; no fitting/evaluation."""
from pathlib import Path
import hashlib
import json
import platform
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]

def read(rel): return json.loads((ROOT/rel).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def save(rel,obj):
    p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    assert platform.system()=='Linux' and Path(ROOT).resolve().is_relative_to(Path(__file__).resolve().parents[3])
    audit=read('provenance/data_audit.json')
    split=read('configs/data_split_lock.json')
    pilot=read('results/train_pilot_v1/pilot_summary.json')
    cost=read('results/train_pilot_v1/cost_projection.json')
    core=read('results/core_checks.json')
    verify=read('results/artifact_verification.json')
    source=read('provenance/source_code_comparison.json')
    endpoint=read('results/pilot_full_endpoint_diagnostic.json')
    summaries=audit['split_summary']
    methods=['ccg','oof_global','knn_empirical_gain','plugin_eig','posterior_mean_separation']
    nice={'ccg':'CCG','oof_global':'Global OOF','knn_empirical_gain':'kNN empirical gain','plugin_eig':'Plug-in EIG','posterior_mean_separation':'Posterior separation'}
    tasks={'cooler':'冷却器','valve':'阀','pump':'泵内泄漏','accumulator':'蓄能器'}
    rows=[]
    for task,zh in tasks.items():
        levels=list(summaries['train']['labels'][task])
        vals=[' / '.join(str(summaries[s]['labels'][task][v]) for v in levels) for s in ['train','validation','test']]
        rows.append('| '+ ' | '.join([zh,' / '.join(levels),*vals])+' |')
    method_rows=[]
    for method in methods:
        matches=[r for r in pilot['method_results'] if r['method']==method]
        method_rows.append(f"| {nice[method]} | {sum(r['n_queries'] for r in matches)} | {sum(r['total_seconds'] for r in matches):.3f} | {pilot['four_task_equal_weight_bac_auc_0_4'][method]:.6f} |")
    lock=pilot['plugin_numerical_lock']
    audit_error=max(max(c['prefix_max_abs_nats'],c['independent_seed_max_abs_nats']) for c in lock['global_checks'])
    numerical_seconds=cost['numeric_audit_total_seconds']
    endpoint_rows='\n'.join(f"| {tasks[t]} | {v['bac']*100:.2f}% | {v['nll_nats']:.6f} |" for t,v in endpoint['results'].items())
    full_fit=sum(v['seconds'] for k,v in pilot['full_and_reduced_bank_fits'].items() if k.startswith('full_train_'))
    pilot_fit=sum(v['seconds'] for k,v in pilot['full_and_reduced_bank_fits'].items() if k.startswith('pilot_excluding_'))
    val_minutes=cost['projected_seconds']['validation']/60
    test_minutes=cost['projected_seconds']['test']/60
    report=f'''# HYD-001 液压数据接入与训练来源小试记录

状态：数据接入、划分冻结、五方法接入和训练来源小试已完成；验证/测试尚未评分。全部模型拟合、数值检查、结果核查均在4090服务器执行。本轮采用该服务器CPU的NumPy/SciPy计算，限制2个BLAS线程、nice=10，没有修改GPU驱动或共享环境。DIME适配未启动。

## 数据与读取单位

UCI官方原始包包含2,205个60秒循环、17个数据序列、4个部件标签和1个稳定标志。原包SHA256：`{split['archive_sha256']}`。全部通道尺寸及有限值检查通过；完整物理通道循环重复数为{sum(len(x)-1 for x in audit['exact_duplicate_cycle_sets'])}。原始行号作为cycle_id，未建立新的窗口样本。

| 通道 | 数量 | 采样率 | 每循环点数 | 主实验 |
|---|---:|---:|---:|---|
| PS1—PS6 压力 | 6 | 100 Hz | 6000 | 纳入 |
| EPS1 电机功率 | 1 | 100 Hz | 6000 | 纳入 |
| FS1—FS2 流量 | 2 | 10 Hz | 600 | 纳入 |
| TS1—TS4 温度 | 4 | 1 Hz | 60 | 纳入 |
| VS1 振动 | 1 | 1 Hz | 60 | 纳入 |
| CE、CP、SE 虚拟/派生量 | 3 | 1 Hz | 60 | 不作为独立付费通道 |

每个物理通道固定提取均值、总体标准差、最小值、最大值，得到`[2205,14,4]`；读取一组揭示四项统计量，成本只加1。组内Gaussian采用对角近似，四项似然相加；类内上下文距离按组内统计量数归一。此为原标量CCG的分组接口适配，不改变核心估值规则。

## 冻结划分与分组

原文件没有独立设备、运行或批次ID。以连续且四部件设定不变的区段构造{audit['n_groups']}个代理组；稳定标志不打断组。分组后采用固定种子2026111901，以标签边际/稳定标志平衡60/20/20目标，未查看模型表现选划分。保留所有循环。区段是可核查的分组代理，不能视为独立设备重复实验；相邻区段仍可能具有热状态/时间关联。

| 集合 | 循环数 | 组数 | 稳定/未稳定 |
|---|---:|---:|---|
'''
    for name,zh in [('train','训练'),('validation','验证'),('test','测试')]:
        s=summaries[name];report+=f"| {zh} | {s['cycles']} | {s['groups']} | {s['stable_flag']['0']} / {s['stable_flag']['1']} |\n"
    report+='''
| 任务 | 原始标签顺序 | 训练数量 | 验证数量 | 测试数量 |
|---|---|---|---|---|
'''+ '\n'.join(rows)+f'''

四任务共用循环划分清单。训练五折循环数为{pilot['training_fold_counts']}，整组不跨折。先拟合四个全训练模型供未来正式评价，再以训练fold0为小试查询来源，训练fold1—4的{pilot['full_and_reduced_bank_fits']['pilot_excluding_fold0_cooler']['n_train']}条记录独立拟合小试模型/参考库；五方法在每任务同一24条查询上运行。真实标签只用于训练或事后计算指标，不进入候选评分器。

## 运行结果与检查

- 原标量实现等价、物理组原子更新、OOF隔离及联合积分检查：`results/core_checks.json`，状态`{core['status']}`。
- 保存产物独立核查：`results/artifact_verification.json`，状态`{verify['status']}`。
- Plug-in EIG固定每类{lock['global_n_samples_per_class']}个联合Sobol样本；Q加倍/独立scramble在八个bank的检查状态`{lock['status']}`，最大差{audit_error:.8f} nat，阈值0.01 nat。该检查覆盖当前预定训练状态，不表示对所有未来状态的误差上界。
- 全训练四任务Gaussian/OOF构建含落盘{full_fit:.3f}秒；四个小试bank构建{pilot_fit:.3f}秒；积分数值核查{numerical_seconds:.3f}秒；小试整段{pilot['total_seconds']:.3f}秒。

下表是训练来源内部小试，仅用于核验运行结果和记录量级，不作为外部性能结论。四任务共96个查询-任务对，不是96个独立设备运行。

| 方法 | 查询-任务对 | 0—4读取路径耗时/秒 | 四任务平均BAC-AUC |
|---|---:|---:|---:|
'''+ '\n'.join(method_rows)+f'''

各任务0—4的BAC/NLL、逐步路径、后验、预测/实际收益见`results/train_pilot_v1/`。保留了所有五法结果，没有按表现更换特征、参数、划分或样本。首轮数据准备因把稳定标志误当成每折必须覆盖的诊断类别而中止；修正为仅四任务需覆盖后通过，原脚本与失败日志均保留。这是数据完整性断言修正，未使用模型结果。

**新增探索性端点核查。** 因低预算下阀、泵和蓄能器诊断偏弱，额外使用完全相同的24条/任务查询及已保存的排除fold0模型，计算全14通道后验。没有新训练、新样本或验证/测试访问，未改变正式协议。

| 任务 | 全14通道BAC | 全14通道NLL/nats |
|---|---:|---:|
{endpoint_rows}

除冷却器外，全信息端点仍偏弱，表明当前问题不限于候选选择。固定统计特征、对角Gaussian及组间分布差异的各自作用尚未分解。下一轮应先在训练来源内核查诊断表示适配，再决定是否用当前冻结方案进入正式验证；本轮完整保留这些负向观察，不根据它们重选划分或参数。

## 一页正式评价方案

1. **对象**：冻结四任务、14物理组、4统计量及当前训练/验证/测试清单；未来各任务五方法共享full_train模型和相应参考库。
2. **预算**：完整BAC/NLL曲线为整数预算0—14；主要指标为0—4的归一化BAC梯形面积，四任务等权平均。
3. **主要比较**：CCG减Global OOF的四任务平均BAC-AUC；其他三种对照及逐任务指标为辅助。h=0.5、κ=8、k=40固定，不搜索参数。
4. **统计**：2,000次代理组级配对bootstrap，四任务/各方法共享抽样组；固定模型，种子2026111904，记录缺失类别重抽次数。
5. **停止与边界**：Gaussian参数为闭式拟合，没有优化器早停；每条路径固定执行指定预算，无停止策略扩展。未来先单次开发验证比较，最终测试另待指令。本轮两个集合均未预测。
6. **成本**：按当前小试路径时间和参考库规模外推，四任务×五法×0—14预算的验证预测约{val_minutes:.2f}分钟，测试预测约{test_minutes:.2f}分钟。实际执行建议预留该预测值的约1.5—2倍；建库、精度核查、bootstrap、I/O和共享服务器负载另计。这是外推而非已完成正式评价的计时。

## 文件与复现

服务器根目录：`{ROOT}`。本机仅镜像代码和证据记录。正式入口配置`configs/protocol.json`；划分锁`configs/data_split_lock.json`；逐循环与区段清单`splits/`；原始包与文件`data/raw/`；四个full_train模型和四个pilot模型`models/`；全过程日志`logs/`。

```bash
cd {ROOT}
python -B scripts/download_uci.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B scripts/prepare_data.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B scripts/check_grouped_core.py --project-root vendor/original_workspace --output results/core_checks.json
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 python -u -B scripts/run_train_pilot.py --train-only --projection-validation-count 422 --projection-test-count 423
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B scripts/check_pilot_full_endpoint.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -B scripts/verify_artifacts.py
python -B scripts/build_record.py
```

拟合/划分脚本拒绝覆盖冻结产物；上述是已执行链的复现入口，独立复现应在新的实验副本执行，不能清除本轮输出后重跑。无需修改系统驱动或安装共享依赖。

## 当前阻碍与交接

当前没有阻断五方法流程运行的实现问题。是否适合形成外部性能结论，需下一轮在冻结验证集执行一次比较；本轮小试不替代该步骤。现有记录不提供独立批次ID，因此正式结论应保持“同台架未见设定区段”范围。暂不扩展DIME、不改稿、不跑最终测试。
'''
    (ROOT/'README.md').write_text(report,encoding='utf-8')
    save('provenance/source_references.json',{
        'uci_page':'https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems',
        'dataset_doi':'https://doi.org/10.24432/C5CW21',
        'original_measurement_paper_doi':'10.1109/I2MTC.2015.7151267',
        'virtual_sensor_confirmation':'https://www.lmt.uni-saarland.de/sitemedia/pdfs/PING/PING_Condition_Monitoring_2017-01-05.pdf',
        'virtual_sensor_confirmation_pages_1based':[12,16],
        'original_code_sha256_comparison':source,
        'dataset_documentation':'data/raw/uci_original/description.txt and documentation.txt'})
    save('completion.json',{'experiment_id':'HYD-001','status':'completed_training_only_pilot','completed_utc':datetime.now(timezone.utc).isoformat(),
         'server_root':str(ROOT),'n_cycles':2205,'physical_channels':14,'statistics_per_channel':4,'split_summary':summaries,
         'pilot_total_seconds':pilot['total_seconds'],'integration_status':lock['status'],'artifact_verification_status':verify['status'],
         'validation_evaluated':False,'test_evaluated':False,'paper_modified':False,'dime_task_started':False,
         'remaining_gate':'await user instruction before formal validation or final test evaluation'})
    files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='record_manifest.json']
    save('record_manifest.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)]})
    print(json.dumps({'status':'recorded','server_root':str(ROOT),'pilot_seconds':pilot['total_seconds'],'validation_minutes_projected':val_minutes,'test_minutes_projected':test_minutes,'files':len(files)}))

if __name__=='__main__': main()
