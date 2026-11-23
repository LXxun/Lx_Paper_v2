"""Build HYD-002 paper-ready records from server-produced artifacts; no new fit."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent/'hydraulic_external_validation'


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    assert platform.system() == 'Linux' and ROOT.is_relative_to('/home/ubuntu/lx_project')
    assert not (ROOT/'README.md').exists()
    s=json.loads((ROOT/'results/diagnostic_v1/summary.json').read_text())
    audit=json.loads((ROOT/'results/input_audit.json').read_text())
    feature=json.loads((ROOT/'provenance/train_feature_audit.json').read_text())
    verify=json.loads((ROOT/'results/verification.json').read_text())
    assert verify['all_passed'], 'Independent verification must pass before completion.'
    cuda=json.loads((ROOT/'provenance/cuda_probe.json').read_text())
    rows=s['rows']
    tasks=['cooler','valve','pump','accumulator']
    by={(r['representation'],r['model'],r['task']):r for r in rows}
    tab=['| 特征与诊断器 | 冷却器BAC | 阀BAC | 泵BAC | 蓄能器BAC | 四任务平均BAC | 平均NLL/nats |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for a in s['equal_task_aggregates']:
        vals=[100*by[(a['representation'],a['model'],t)]['oof']['bac'] for t in tasks]
        tab.append('| '+a['representation']+' / '+a['model']+' | '+' | '.join(f'{v:.2f}%' for v in vals)+f" | {100*a['mean_oof_bac']:.2f}% | {a['mean_oof_nll_nats']:.6f} |")
    contrasts=['| 配对比较 | 四任务平均BAC差/百分点 | 95%区间/百分点 | 平均NLL差/nats | 95%区间/nats |',
               '|---|---:|---|---:|---|']
    for c in s['paired_comparisons']:
        b,n=c['equal_task_mean']['bac'],c['equal_task_mean']['nll_nats']
        contrasts.append(f"| {c['comparison']} | {100*b['difference']:+.3f} | [{100*b['ci95']['lower']:+.3f}, {100*b['ci95']['upper']:+.3f}] | {n['difference']:+.6f} | [{n['ci95']['lower']:+.6f}, {n['ci95']['upper']:+.6f}] |")
    samples=[]
    for t in tasks:
        r=by[('R0','gaussian',t)]
        p=audit['pilot_tasks'][t]['independent_endpoint']
        samples.append({'task':t,'old_balanced_pilot_n':24,'old_pilot_bac':p['bac'],
                        'fold0_n':r['folds'][0]['n_held'],'whole_fold0_bac':r['folds'][0]['oof_held']['bac'],
                        'all_five_fold_n':1360,'pooled_oof_bac':r['oof']['bac']})
    dump(ROOT/'results/pilot_vs_full_training_oof.json',{'scope':'post-run descriptive summary from existing predictions; no new fit','results':samples})
    with (ROOT/'results/main_diagnostic_table.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['representation','model','task','n_oof','bac','nll_nats','mean_fold_train_bac','mean_fold_train_nll_nats'])
        for r in rows:w.writerow([r['representation'],r['model'],r['task'],r['oof']['n'],r['oof']['bac'],r['oof']['nll_nats'],r['mean_fold_train_bac'],r['mean_fold_train_nll_nats']])
    with (ROOT/'results/paired_contrasts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['comparison','task','metric','difference','ci95_lower','ci95_upper'])
        for c in s['paired_comparisons']:
            for task,entries in list(c['tasks'].items())+[('equal_task_mean',c['equal_task_mean'])]:
                for metric,v in entries.items():w.writerow([c['comparison'],task,metric,v['difference'],v['ci95']['lower'],v['ci95']['upper']])
    sample_table=['| 任务 | 原24条pilot BAC | 原fold0全部330条BAC | 全训练五折1360条BAC |','|---|---:|---:|---:|']
    for r in samples: sample_table.append(f"| {r['task']} | {100*r['old_pilot_bac']:.2f}% | {100*r['whole_fold0_bac']:.2f}% | {100*r['pooled_oof_bac']:.2f}% |")
    text=f'''# HYD-002 训练来源诊断表示与模型适配

本轮已完成：原始数据/保存模型独立核查、两种固定表示×三种固定模型×四任务×五折共120次拟合、24组OOF预测和2000次配对组bootstrap。所有数值计算在4090服务器执行。未预测验证/测试集，未更改HYD-001、Paper_lx_v5、CCG算法及正式外部评价协议；DIME仍未启动。

## 研究问题与固定设计

HYD-001的阀、泵和蓄能器在全14通道端点仍偏弱。本轮检验：是否存在标签/实现问题，原小试能否代表整个训练来源，以及表示和诊断模型适配能否改善跨组预测。

固定沿用原1360条训练循环、78个代理组和五折[330,330,180,340,180]。每条循环只产生一次OOF预测；标准化仅在折训练补集中拟合。没有新划分、删样本、阈值选择或参数搜索。R0为每通道整60秒的均值/总体标准差/最小值/最大值；R1保留R0，另加六个连续10秒段各自的均值和总体标准差，总共14×16维。分段只增加同一物理通道内部特征，不生成新样本，仍一通道一次读取成本。

Gaussian使用原实现；LDA为lsqr、自动收缩协方差、均匀先验；RF固定200棵树、叶最小样本2、balanced权重和随机种子2026112001，其余为当前sklearn默认。仅比较全14通道诊断端点，不运行选证策略。R1含R0，因此与Gaussian的比较也改变了相加似然项数量；不将结果单独归因为信息增加或协方差。

## 独立核查

原始训练行/四标签/14通道四统计、清单和组隔离、已保存参数、原始物理单位独立Gaussian后验及原24条端点共{len(audit['checks'])}项检查全部通过。原始特征最大差为0；原1360条保存OOF后验复现见summary.json的saved_gaussian_oof_reproduction。新特征数值只解析原始文件的训练行；验证/测试文件仅参与字节哈希保护，无数值评价。

## 完整对照结果

所有表格均为探索性训练来源分组OOF。BAC为类召回等权平均，四任务再等权平均；NLL越低越好。

{chr(10).join(tab)}

RF概率在1e-12下截断后重新归一，Gaussian/LDA直接用未截断log-softmax。因此RF NLL计算口径已单列，不隐去该差异。训练拟合指标是五折模型训练指标均值，OOF指标则合并每条留出预测后计算，两者并非完全相同加权口径。

## 配对差值与区间

{chr(10).join(contrasts)}

2000次重采样以原连续四设定区段作为代理组，所有任务/方法共用抽样，seed=2026112002；缺少任一目标类别的抽样重抽，本次重抽{s['bootstrap']['rejected_draws']}次。以上是固定OOF预测下的探索性条件区间，未重新拟合模型，也不是跨设备或独立确认区间。未对7组探索性比较作多重比较校正。

## 小试样本与整体训练来源

{chr(10).join(sample_table)}

原小试确实不能代表所有训练折的量级；但阀、泵、蓄能器在全部五折原Gaussian下仍偏弱，因此不能把问题仅归于24条样本。fold0的330条中200条来自group129；原pilot的实际组比例见input_audit.json，不把200/330当作pilot权重。

## 观察与解释

1. **数据具有可诊断信号。** R1+LDA四任务平均BAC为95.54%，阀100%、泵99.89%；表示/模型适配能显著改变本训练分组预测结果。没有证据支持“液压数据无法用于诊断”的结论。
2. **不能仅给原Gaussian增加统计量。** R1使Gaussian平均BAC从37.84%升到49.28%，但NLL从49.399938升到285.356848。相关统计量在对角模型中反复相加、模型失配与高置信错误，是合理解释，尚未被单因素因果消融隔离。
3. **信息时序和诊断模型都值得处理。** R0+LDA已经把泵BAC提高到99.31%；阀则从R0+LDA的31.47%升至R1+LDA的100%。这分别支持模型和时间局部表示的重要性，但不将LDA/RF对比全部归因为某一机制。
4. **概率质量需要与BAC分开观察。** R1+LDA冷却器BAC为98.20%，但NLL=3.507162，高于R0+LDA的2.450941；R1+RF冷却器BAC约74.09%。不能根据四任务平均BAC选择模型后就假设其后验已适于收益估计。
5. **稳定标记分层不能简单横比。** 未稳定训练子集610条中阀/泵仅含一个目标类，蓄能器仅含两个类。脚本将缺类子集完整BAC设为空，另列present-class BAC，不将两者混为同一指标。所有样本均保留。

本轮没有测量CCG相对Global OOF等策略的提升。LDA的跨通道相关性处理也不能直接替换现有可加Gaussian后验而保持所有条件收益计算不变。

## 计算与复现

原始特征准备及来源哈希保护：{feature['total_seconds']:.3f}秒；独立输入审计：{audit['elapsed_seconds']:.3f}秒；120次拟合、预测、bootstrap和落盘：{s['elapsed_seconds']:.3f}秒。模型均在服务器CPU运行，限制2线程、nice=10。CUDA实测available={cuda['cuda_available']}，当前进程可见设备数{cuda['cuda_device_count']}，张量计算成功；没有将本轮CPU计时误报为GPU加速计时，也未更改驱动或环境。

根目录：`{ROOT}`。来源：`{SOURCE}`。冻结协议为configs/protocol.json，运行前代码哈希为provenance/code_frozen_before_run.json；特征为data/train_temporal.npz，24组预测和逐折记录为results/diagnostic_v1，独立核验为results/verification.json。

```bash
cd {ROOT}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
nice -n 10 /home/ubuntu/anaconda3/bin/python -u -B scripts/prepare_train_features.py --root "$PWD" --source-root ../hydraulic_external_validation
nice -n 10 /home/ubuntu/anaconda3/bin/python -u -B scripts/audit_inputs.py --root "$PWD" --source-root ../hydraulic_external_validation
nice -n 10 /home/ubuntu/anaconda3/bin/python -u -B scripts/run_diagnostic.py --root "$PWD" --source-root ../hydraulic_external_validation
nice -n 10 /home/ubuntu/anaconda3/bin/python -u -B scripts/verify_results.py --root "$PWD" --source-root ../hydraulic_external_validation
nice -n 10 /home/ubuntu/anaconda3/bin/python -u -B scripts/build_record.py
```

以上是已执行链的复现命令，脚本拒绝覆盖已有产物；再次复现需使用新的目录。不是要求清除本轮结果后重跑。此次运行无拟合警告、无失败后重试、无模型/参数追加搜索。

## 下一步边界

建议先设计并核验能在部分观测下计算后验、且与五种选证方法一致的相关性诊断后端；保留R1分段表示为训练证据支持的候选。先做训练折局部后验/候选收益和概率质量检查，再冻结后进入一次开发验证。此建议未在本轮自动执行；正式测试仍待后续指令。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    dump(ROOT/'completion.json',{'experiment':'HYD-002','utc':datetime.now(timezone.utc).isoformat(),
                                'status':'complete','source_preserved':True,'paper_modified':False,
                                'validation_test_scored':False,'results':'results/diagnostic_v1/summary.json',
                                'input_audit_passed':audit['all_passed'],'verification':'results/verification.json'})
    print('Record written:',ROOT/'README.md')


if __name__=='__main__':main()
