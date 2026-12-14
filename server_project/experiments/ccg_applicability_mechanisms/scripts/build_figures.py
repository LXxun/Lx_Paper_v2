#!/usr/bin/env python3
"""Five compact exploratory mechanism figures from frozen full-precision CSVs.

Run plotting on the authorized server; no fitting, resampling, or policy scoring.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,platform
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

TASKS=['cooler','valve','pump','accumulator']
TASK_LABELS={'cooler':'Cooler','valve':'Valve','pump':'Pump','accumulator':'Accumulator','macro4':'Four-task mean'}
PANELS=[(f'hydraulic_{t}_test',TASK_LABELS[t],'low_budget_t_lt_4') for t in TASKS]+[('tep_fresh','TEP: Run141–160','decision_t_lt_16')]
CONTROLS=[('ccg_deploy','ccg','Likelihood\nOOF → deploy'),
          ('ccg_outer_r','ccg','Outer q → r\nOOF reference'),
          ('ccg_deploy_outer_r','ccg_deploy','Outer q → r\nDeploy reference')]
COLORS={'ccg':'#D55E00','global':'#009E73','knn':'#0072B2','candidate_mse':'#0072B2','centered_error_mse':'#CC79A7'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(v,m):
    if not bool(v):raise ValueError(m)
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def get(rows,**match):
    found=[r for r in rows if all(str(r.get(k))==str(v) for k,v in match.items())]
    require(len(found)==1,f'Expected exactly one CSV row for {match}, got {len(found)}');return found[0]
def val(r,k='value'):
    x=float(r[k]);require(np.isfinite(x),f'Nonfinite plotted value: {k}: {r}');return x
def finish(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E8E8E8',linewidth=.7,zorder=0)
    ax.tick_params(direction='out',width=.8);ax.set_axisbelow(True)
def error(ax,x,row,**kwargs):
    point=val(row,'difference');lo=val(row,'ci_low');hi=val(row,'ci_high')
    require(lo<=hi,'Reversed interval')
    # Draw endpoints directly: percentile intervals need not contain the point.
    color=kwargs.pop('color','#0072B2');offset=kwargs.pop('offset',0.)
    ax.plot([x+offset,x+offset],[lo,hi],color=color,lw=1.35,zorder=3)
    ax.plot([x+offset-.035,x+offset+.035],[lo,lo],color=color,lw=1.35)
    ax.plot([x+offset-.035,x+offset+.035],[hi,hi],color=color,lw=1.35)
    ax.plot(x+offset,point,color=color,markersize=6,linestyle='none',zorder=4,**kwargs)
def export(fig,folder,stem):
    for ext in ['pdf','svg','png']:
        fig.savefig(folder/f'{stem}.{ext}',dpi=300 if ext=='png' else None,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--output-name',default='figures',help='Independent figure subdirectory under the experiment root')
    a=ap.parse_args();root=a.root.resolve()
    require(platform.system()=='Linux' and Path(root).resolve().is_relative_to(Path(__file__).resolve().parents[3]),'Numerical plotting must run on the authorized server')
    require(Path(a.output_name).name==a.output_name and a.output_name not in ('.','..'),'Output name must be one directory name')
    analysis=root/'analysis/mechanisms';folder=root/a.output_name
    require(not folder.exists() or not any(folder.iterdir()),'Preserve nonempty figure directory; use a separate output root')
    required=[analysis/'completion.json',analysis/'metrics.csv',analysis/'paired_comparisons.csv',analysis/'support_mean_sd.csv',
              root/'results/hydraulic_trajectory_summary.csv',root/'results/hydraulic_budget_gap_contributions.csv',Path(__file__).resolve()]
    require(json.loads((analysis/'completion.json').read_text())['status']=='PASS','Analysis incomplete')
    hashes={str(p):sha(p) for p in required};metrics=read_csv(analysis/'metrics.csv');pairs=read_csv(analysis/'paired_comparisons.csv')
    support=read_csv(analysis/'support_mean_sd.csv');trajectory=read_csv(root/'results/hydraulic_trajectory_summary.csv');contributions=read_csv(root/'results/hydraulic_budget_gap_contributions.csv')
    folder.mkdir(exist_ok=True);values={'analysis_type':'exploratory; all cohorts previously observed','figures':{}};captions={}
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':11,'axes.titlesize':12,'axes.labelsize':11,
                         'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'axes.linewidth':.8,'savefig.facecolor':'white','figure.facecolor':'white','mathtext.fontset':'dejavuserif'})

    # 1. Locate the trajectory gap: signed per-budget contributions plus total CI.
    fig,axes=plt.subplots(1,2,figsize=(14.5,6.6),sharey=True)
    stage_colors=['#56B4E9','#0072B2','#009E73','#E69F00'];used=[]
    tasks=TASKS+['macro4'];method_order=[('plugin_eig','EIG'),('knn_empirical_gain','kNN')]
    for pi,(cohort,ax) in enumerate(zip(['development','test'],axes)):
        labels=[]
        for ti,task in enumerate(tasks):
            if ti%2==0:ax.axhspan(2*ti-.48,2*ti+1.48,color='#F6F6F6',zorder=0)
            for mi,(method,label) in enumerate(method_order):
                y=2*ti+mi;labels.append(f'{TASK_LABELS[task]} · {label}');positive=negative=0.;total=0.
                zero=get(contributions,cohort=cohort,task=task,method=method,diagnostic_budget=0)
                require(abs(val(zero,'AUC_contribution_pp'))<1e-10,'Budget-zero gap is nonzero')
                for b,color in zip(range(1,5),stage_colors):
                    row=get(contributions,cohort=cohort,task=task,method=method,diagnostic_budget=b);v=val(row,'AUC_contribution_pp');used.append(dict(row))
                    left=positive if v>=0 else negative;ax.barh(y,v,left=left,height=.64,color=color,edgecolor='white',linewidth=.35,zorder=2)
                    if v>=0:positive+=v
                    else:negative+=v
                    total+=v
                row=get(trajectory,cohort=cohort,task=task,method=method);point=val(row,'difference_vs_ccg_pp');used.append(dict(row))
                require(abs(total-point)<1e-9,'Displayed budget contributions do not sum to trajectory AUC gap')
                lo,hi=val(row,'ci_low'),val(row,'ci_high');ax.plot([lo,hi],[y,y],color='#222222',lw=1.1,zorder=5)
                ax.plot([lo,lo],[y-.10,y+.10],color='#222222',lw=1.1,zorder=5);ax.plot([hi,hi],[y-.10,y+.10],color='#222222',lw=1.1,zorder=5)
                ax.plot(point,y,'o',color='#222222',markersize=3.7,zorder=6)
        n=get(trajectory,cohort=cohort,task='macro4',method='ccg')['sources']
        ax.set_title(f'({chr(97+pi)}) {cohort.capitalize()} cycles (n = {n})',pad=10)
        ax.axvline(0,color='#555555',ls='--',lw=1);ax.set_yticks(np.arange(10),labels);ax.set_ylim(9.55,-.55)
        ax.set_xlabel('Low-budget BAC-AUC difference (percentage points)\nPositive favors EIG or kNN over CCG')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#E8E8E8',lw=.7,zorder=0);ax.set_axisbelow(True)
    handles=[Patch(facecolor=c,label=f'Budget {b}') for b,c in zip(range(1,5),stage_colors)]
    handles+=[Line2D([0],[0],color='#222222',marker='o',lw=1,label='Total difference and paired 95% interval')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.01),ncol=5,frameon=False)
    fig.subplots_adjust(top=.88,bottom=.15,left=.17,right=.99,wspace=.16)
    export(fig,folder,'hydraulic_budget_gap_attribution');values['figures']['hydraulic_budget_gap_attribution']=used
    captions['hydraulic_budget_gap_attribution']='Exploratory attribution of the previously evaluated hydraulic acquisition gap. Colored signed segments are the contributions of budgets 1–4 to normalized BAC-AUC over budgets 0–4; budget 0 contributes zero. The black point and line show the TOTAL method-minus-CCG difference and its paired 95% proxy-group bootstrap interval, not component intervals. All four tasks and the equal-task mean are retained. Contributions locate when a gap appears along each autonomous policy trajectory; they do not isolate the causal effect of a single action.'

    # 2/3. Same-state single-factor replacements, with separate axes per task.
    for which in ['estimation','selection']:
        fig,axes=plt.subplots(2,3,figsize=(14.5,8.1));axes=axes.ravel();used=[]
        plotted=[('candidate_mse','Candidate MSE','o'),('centered_error_mse','Centered error MSE','s')] if which=='estimation' else [('selected_gain','Selected actual gain','o')]
        for pi,(dataset,title,scope) in enumerate(PANELS):
            ax=axes[pi]
            for j,(metric,label,marker) in enumerate(plotted):
                offset=(-.085 if j==0 else .085) if which=='estimation' else 0.
                color=COLORS.get(metric,'#0072B2')
                for ci,(left,right,_) in enumerate(CONTROLS):
                    row=get(pairs,dataset=dataset,scope=scope,left=left,right=right,metric=metric);used.append(dict(row))
                    error(ax,ci,row,marker=marker,color=color,offset=offset)
            ax.axhline(0,color='#555555',lw=1,ls='--');finish(ax);ax.set_xticks(range(3),[c[2] for c in CONTROLS],fontsize=9.5)
            ax.set_xlim(-.4,2.4);ax.set_title(f'({chr(97+pi)}) {title}')
            ax.set_ylabel('Error change (nats$^2$)\nNegative favors replacement' if which=='estimation' else 'Selected actual gain change (nats)\nPositive favors replacement')
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2),useMathText=True)
        axes[-1].axis('off')
        axes[-1].text(.05,.80,'Shared states and frozen diagnostic',weight='bold',transform=axes[-1].transAxes)
        axes[-1].text(.05,.68,'Hydraulic: decision budgets 0–3\nTEP: decision budgets below 16\n\nIntervals: paired 95% bootstrap\nEach panel retains its own scale\n\nq in the gain denominator is fixed.',va='top',linespacing=1.7,transform=axes[-1].transAxes)
        handles=[Line2D([0],[0],color=COLORS.get(metric,'#0072B2'),marker=marker,ls='none',label=label) for metric,label,marker in plotted]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=len(handles),frameon=False)
        fig.subplots_adjust(top=.91,bottom=.11,left=.075,right=.99,wspace=.43,hspace=.60)
        stem=f'controlled_{which}_changes';export(fig,folder,stem);values['figures'][stem]=used
        captions[stem]=('Exploratory paired changes on identical observed states. The reference-likelihood replacement exchanges OOF for full-deployment likelihoods while retaining diagnostic q, outer weights, kernel and shrinkage. The other controls replace only outer class weights q by the original kNN neighborhood class frequencies r; q in the gain denominator remains fixed. Hydraulic tasks use test cycles at decision budgets 0–3, and TEP uses Run141–160 states at t<16. Error bars are paired source/proxy-group bootstrap 95% intervals. Panels use their own vertical scales; raw error magnitudes are not a cross-dataset ranking. '+
                        ('Candidate MSE decomposes exactly into squared state-level mean error plus candidate-centered error MSE; the two plotted quantities must not be added.' if which=='estimation' else 'Selected actual gain is the realized log-score improvement of the chosen candidate. It is not conditional-oracle regret and does not by itself establish improvement along an autonomous trajectory.'))

    # 4. Reference support, normalized separately to each method's own full bank.
    fig,axes=plt.subplots(2,3,figsize=(14.5,7.7));axes=axes.ravel();used=[]
    for pi,(dataset,title,scope) in enumerate(PANELS):
        ax=axes[pi]
        for family,label,marker in [('ccg','CCG','s'),('global','Global OOF','^'),('knn','kNN empirical gain','o')]:
            rows=[get(support,dataset=dataset,scope=scope,family=family,fraction_percent=f,metric='candidate_mse') for f in (25,50,100)]
            baseline=val(rows[-1],'mean');require(baseline>0,'Cannot normalize a zero full-bank MSE')
            means=np.array([val(r,'mean') for r in rows])/baseline;sd=np.array([val(r,'between_subset_seed_sd') for r in rows])/baseline
            for r,v,e in zip(rows,means,sd):used.append({**r,'normalizing_full_bank_mse':baseline,'normalized_mse':float(v),'normalized_subset_sd':float(e)})
            ax.errorbar([25,50,100],means,yerr=sd,fmt=marker+'-',color=COLORS[family],lw=1.5,capsize=3,markersize=5,label=label)
        finish(ax);ax.axhline(1,color='#666666',ls='--',lw=.9);ax.set_xticks([25,50,100]);ax.set_xlim(18,107)
        ax.set_xlabel('Requested reference fraction (%)');ax.set_ylabel('MSE / own full-reference MSE')
        ax.set_title(f'({chr(97+pi)}) {title}')
    axes[-1].axis('off');axes[-1].text(.05,.82,'Reference retrieval sensitivity',weight='bold',transform=axes[-1].transAxes)
    axes[-1].text(.05,.69,'Points: mean of 5 subset seeds\nBars: subset-seed SD, not 95% CI\n100%: one fixed reference bank\n\nEach method is normalized to itself.\nDiagnostic and OOF terms stay fixed.\nActual retained counts are recorded.',va='top',linespacing=1.65,transform=axes[-1].transAxes)
    handles=[Line2D([0],[0],color=COLORS[f],marker=m,label=l) for f,l,m in [('ccg','CCG','s'),('global','Global OOF','^'),('knn','kNN empirical gain','o')]]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False)
    fig.subplots_adjust(top=.91,bottom=.10,left=.075,right=.99,wspace=.36,hspace=.43)
    export(fig,folder,'reference_support_sensitivity');values['figures']['reference_support_sensitivity']=used
    captions['reference_support_sensitivity']='Exploratory sensitivity to reference retrieval support. Within each panel and method, candidate MSE is divided by that method\'s observed full-reference MSE. At 25% and 50%, points are means across five fixed nested reference-subset seeds and bars are between-subset-seed standard deviations, NOT bootstrap confidence intervals. The full bank is represented once, with zero subset SD. TEP uses class-stratified reference subsets; hydraulic subsets retain whole training proxy groups and append the earliest groups required for class coverage, so actual row/group counts can differ from nominal fractions and are preserved in the result metadata. The diagnostic model, OOF likelihoods, scaler, bandwidth, kappa and k remain fixed. This measures reference-retrieval sensitivity, not training-data efficiency.'

    # 5. SCM exact outer posterior probe, original and deployment likelihood.
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.2),sharey=True);used=[]
    scmpairs=[('ccg_true_outer','ccg','OOF reference','#0072B2','o',-.10),('ccg_deploy_true_outer','ccg_deploy','Deployment reference','#D55E00','s',.10)]
    for pi,(quality,ax) in enumerate(zip(['clean','perturbed'],axes)):
        for gi,name in enumerate([f'scm_{s}_{quality}' for s in [2026111801,2026111802,2026111803]]+[f'scm_equal_mechanism_{quality}']):
            for left,right,label,color,marker,offset in scmpairs:
                row=get(pairs,dataset=name,scope='all_states',left=left,right=right,metric='selection_regret');used.append(dict(row))
                value,lo,hi=[val(row,k) for k in ['difference','ci_low','ci_high']];y=gi+offset
                ax.plot([lo,hi],[y,y],color=color,lw=1.3);ax.plot([lo,lo],[y-.04,y+.04],color=color,lw=1.3);ax.plot([hi,hi],[y-.04,y+.04],color=color,lw=1.3)
                ax.plot(value,y,marker,color=color,markersize=5.5)
        ax.axvline(0,color='#555555',ls='--',lw=1);ax.axhline(2.5,color='#BBBBBB',lw=.8)
        ax.set_yticks(range(4),['G1','G2','G3','Equal-mechanism mean']);ax.set_ylim(3.45,-.45)
        ax.set_xlabel('Oracle regret change (nats)\nNegative favors true outer probabilities');ax.set_title(f'({chr(97+pi)}) {quality.capitalize()} diagnosis')
        ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,2),useMathText=True)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E8E8E8',lw=.7);ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([0],[0],color=c,marker=m,label=l) for _,_,l,c,m,_ in scmpairs],loc='upper center',bbox_to_anchor=(.5,1.0),ncol=2,frameon=False)
    fig.subplots_adjust(top=.84,bottom=.19,left=.17,right=.99,wspace=.17)
    export(fig,folder,'scm_true_outer_probability_probe');values['figures']['scm_true_outer_probability_probe']=used
    captions['scm_true_outer_probability_probe']='Retrospective SCM mechanism probe on six fixed conditions. Only the outer class probabilities are replaced by the known true conditional class posterior; the deployed diagnostic posterior in the gain denominator, observed context, class-conditional reference weights and shrinkage remain fixed. OOF and deployment-reference versions are shown separately. Points and bars are paired changes in conditional-oracle selection regret and source-cluster bootstrap 95% intervals. The final row averages the three fixed mechanisms equally and does not represent a population of industrial systems. This true-posterior probe is not deployable on TEP or hydraulic records. All signed differences are shown; effects near 1e-7 nats require numerical-precision review against the original oracle audit.'

    require(hashes=={str(p):sha(p) for p in required},'An input changed while plotting')
    (folder/'figure_values.json').write_text(json.dumps(values,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (folder/'captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (folder/'CAPTIONS.md').write_text('\n\n'.join(f'## {name}\n\n{text}' for name,text in captions.items())+'\n',encoding='utf-8')
    manifest={'status':'PASS','created_utc':datetime.now(timezone.utc).isoformat(),'figure_count':len(captions),'input_sha256':hashes,
              'output_sha256':{p.name:sha(p) for p in folder.iterdir() if p.is_file()},'numerical_execution':'authorized server only','raw_results_modified':False}
    (folder/'completion.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'status':'PASS','figures':str(folder),'figure_count':len(captions)}))

if __name__=='__main__':main()
