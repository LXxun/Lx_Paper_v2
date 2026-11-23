"""Verify the exact deletion scope, write the Chinese record, and package sources."""
from pathlib import Path
import hashlib
import json
import re
import zipfile
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'.build/baseline_latest_zip'
NOTES=ROOT/'notes'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name):return json.loads((NOTES/name).read_text(encoding='utf-8'))
def write(name,value):(NOTES/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
entries=load('deletion_manifest.json')
protected=load('original_preservation.json')
assert all(sha(Path(x['path']))==x['sha256'] for x in protected)
assert len(entries)==42 and all(e['status']=='已删除' for e in entries)
static=load('manuscript_static_checks.json')
assert static['status']=='pass'
assert [static[k] for k in ['figures','tables','algorithms','references']]==[11,18,1,17]
byfile={}
for e in entries:byfile.setdefault(e['file'],[]).append(e)
verified=[]
for rel in static['reachable_tex_files']+['references.bib','latexmkrc']:
    before=(BASE/rel).read_text(encoding='utf-8-sig')
    after=(ROOT/rel).read_text(encoding='utf-8-sig')
    if rel in byfile:
        expected=before
        for e in byfile[rel]:
            assert expected.count(e['actual_tex'])==1
            expected=expected.replace(e['actual_tex'],'',1)
        if rel=='sections/results.tex':
            expected=expected.replace(r'\subsection{Discussion and scope of the findings}',r'\subsection{Discussion}',1)
        assert re.sub(r'\s+','',expected)==re.sub(r'\s+','',after),rel
    else:
        assert sha(BASE/rel)==sha(ROOT/rel),rel
    assert re.findall(r'\\label\{([^}]+)\}',before)==re.findall(r'\\label\{([^}]+)\}',after),rel
    assert re.findall(r'\\(?:begin|end)\{[^}]+\}',before)==re.findall(r'\\(?:begin|end)\{[^}]+\}',after),rel
    for env in ['equation','align','algorithm','tabular','tabularx']:
        pattern=r'\\begin\{'+env+r'\*?\}.*?\\end\{'+env+r'\*?\}'
        assert re.findall(pattern,before,re.S)==re.findall(pattern,after,re.S),(rel,env)
    verified.append(rel)
assert b'To address this challenge' in (ROOT/'sections/abstract.tex').read_bytes()
for folder in ['figures','figure_data']:
    for p in (ROOT/folder).rglob('*'):
        if p.is_file():assert sha(p)==sha(BASE/p.relative_to(ROOT)),str(p)
log=(ROOT/'main.log').read_text(encoding='utf-8',errors='replace')
errors=re.findall(r'(?:Overfull|Underfull) [^\n]*|[^\n]*(?:undefined references|multiply defined|LaTeX Error|Emergency stop|Fatal error)[^\n]*',log,re.I)
assert not errors,errors
pages=len(PdfReader(ROOT/'main.pdf').pages)
oldpages=len(PdfReader(BASE/'main.pdf').pages)
record=[
 '# Paper_lx_v8 定点删句修改记录', '',
 '## 一、基线与执行结果', '',
 '编译入口为最新版 v7 源码压缩包中的 `main.tex`。该压缩包的摘要与2026年11月20日的 v7 PDF一致，包含“To address this challenge”；目录中散放的摘要是旧稿，因此没有用它覆盖定稿摘要。新版另存为 `Paper_lx_v8`，原v7文件保留。', '',
 f'基线在独立目录重新编译成功，共{oldpages}页；删句后新版共{pages}页。实际删除正文41句、Figure 8图注1句，共42句。D01—D42全部唯一匹配并删除；已不存在0项、未执行0项。', '',
 'D31—D41按第5.8节完整11句自然段删除，只计一次。仅清理删除位置的空格和空自然段，无额外指代、语法或过渡句修复。', '',
 '摘要、结论、所有附录、表格、公式、算法、图像文件、实验数值和比较关系均保留。第5.3节全部液压基线比较原样保留。本轮无实验、训练、统计复算或绘图重算。', '',
 '## 二、D01—D42逐项记录', '',
 '下面行号指最新v7压缩包内对应源码；句子删除后不存在新的句子行号。LaTeX宏、引用和数学记法按实际匹配形式列出。', ''
]
for e in entries:
    record += [f"### {e['id']}｜§{e['section']}｜已删除", '',
               f"- 源码位置：`{e['file']}:{e['original_line']}`（修改前基线）。",
               f"- 清单定位：{e['requested_location']}。",
               '- 状态：已删除；未执行原因：无；局部指代或语法修复：无。', '',
               '实际匹配的原句：', '', '```latex', e['actual_tex'], '```', '']
title_source=(BASE/'sections/results.tex').read_text(encoding='utf-8-sig')
title_line=title_source[:title_source.index(r'\subsection{Discussion and scope of the findings}')].count('\n')+1
record += ['## 三、第5.8节标题（单独记录）','',
           f'位置：`sections/results.tex:{title_line}`（修改前基线）。', '',
           '`Discussion and scope of the findings` → `Discussion`。', '',
           '状态：已完成；保留原`\\label{sec:discussion}`、章节编号及相邻自然段。标题改动不计入42句删除数量。', '',
           '## 四、编译、范围与版式检查','',
           f'- 完整论文编译通过，{pages}页、11幅图、18张表、1个算法、17条参考文献；交叉引用稳定。',
           '- 无未定义引用、重复标签、缺失图片、LaTeX语法错误、overfull或underfull排版警告。',
           '- 修改限定于5个章节文件。按去除空白后的逐字符比较，新稿严格等于基线减去42个指定句子并修改一个标题；其他内容不变。',
           '- 所有label、LaTeX环境边界、显示公式、表格和算法逐项核对；其余源码及图像资产按哈希核对。',
           '- 已渲染整稿并检查修改页及相邻页；没有缩小字体、改变图尺寸或新增分页控制。',
           '- 本地环境仍提示Fontconfig配置及缓存algorithm.sty注释编码信息；它们未造成编译失败或PDF缺字。', '',
           '精确差异：`notes/source.diff`；机器可读清单：`notes/deletion_manifest.json`；独立复核：`notes/independent_scope_audit.json`。', '',
           '## 五、复现与交付','',
           '上传`Overleaf_Paper_lx_v8.zip`后选择`main.tex`、XeLaTeX编译器。包内含全部LaTeX子文件、参考文献和图片。', '',
           '原始基线ZIP、PDF及松散文件均未改动。源码包解压后再次编译的结果记录于`notes/final_delivery_checks.json`。', '']
(ROOT/'修改记录_D01-D42_中文.md').write_text('\n'.join(record),encoding='utf-8')
files={ROOT/rel for rel in static['reachable_tex_files']}
files.update(ROOT/n for n in ['references.bib','latexmkrc','README.md','修改记录_D01-D42_中文.md'])
for folder in ['figures','figure_data','scripts']:
    files.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
files.update(NOTES/n for n in ['deletion_manifest.json','source.diff','baseline_and_edit_receipt.json','manuscript_static_checks.json','independent_scope_audit.json'])
archive=ROOT/'Overleaf_Paper_lx_v8.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
target=ROOT/'.build/overleaf_import_check'
assert not target.exists()
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(target)
assert all(sha(p)==sha(target/p.relative_to(ROOT)) for p in files)
write('scope_and_package_checks.json',dict(status='PASS',original_files_unchanged=len(protected),
    source_files_checked=len(verified),body_deletions=41,caption_deletions=1,unmatched=0,unexecuted=0,
    additional_prose_repairs=[],original_pages=oldpages,new_pages=pages,archive_files=len(files),
    archive=str(archive),archive_sha256=sha(archive),latex_errors=errors))
print(json.dumps(dict(status='PASS',pages=pages,archive_files=len(files),original_files_unchanged=len(protected))))
