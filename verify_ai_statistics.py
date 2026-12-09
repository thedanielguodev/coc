"""Independent check of the manuscript's AI statistics, recomputed from the raw trial files.

Does not import any other project script. Prints, per condition: mean estimate, mean signed gap
(and SE), rank agreement, rho with structures destroyed (2013-2024), gaps by destruction group,
exact one-sided sign-flip p for the 1,000+ group, split-half reliability (all 5/5 splits),
Butte estimate and rank; then paired between-condition changes.

    .venv/bin/python verify_ai_statistics.py
"""
import json, csv, math, random, itertools, statistics as st
D='data/'
gt=json.load(open(D+'ground_truth_fire_influence.json'))['by_coc']
truth={k:v['lag0']['pearson_r'] for k,v in gt.items() if v['lag0'].get('pearson_r') is not None}
cocs=sorted(truth)
struct={}
for r in csv.DictReader(open(D+'ca_structures_damage_by_coc_year.csv')):
    if 2013<=int(r['year'])<=2024: struct[r['coc_number']]=struct.get(r['coc_number'],0)+int(float(r['structures_destroyed']))
S={c:struct.get(c,0) for c in cocs}
def rank(x):
    o=sorted(range(len(x)),key=lambda i:x[i]); r=[0]*len(x); i=0
    while i<len(x):
        j=i
        while j+1<len(x) and x[o[j+1]]==x[o[i]]: j+=1
        for k in range(i,j+1): r[o[k]]=(i+j)/2+1
        i=j+1
    return r
def pear(a,b):
    ma,mb=st.mean(a),st.mean(b); sa=math.sqrt(sum((x-ma)**2 for x in a)); sb=math.sqrt(sum((y-mb)**2 for y in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/(sa*sb)
def spear(a,b): return pear(rank(a),rank(b))
def load(f):
    d=json.load(open(D+f)); T=d['trials']
    per={c:[] for c in cocs}; trials=[]
    for t in T:
        m={r['coc_number']:r['estimated_correlation'] for r in t}
        trials.append(m)
        for c in cocs:
            if c in m and m[c] is not None: per[c].append(float(m[c]))
    return d,per,trials
def signflip_p(g):
    # exact one-sided sign-flip test that mean > 0
    obs=sum(g); n=len(g); cnt=0
    for s in itertools.product([1,-1],repeat=n):
        if sum(a*b for a,b in zip(s,g))>=obs-1e-12: cnt+=1
    return cnt/2**n
def split_half(trials):
    n=len(trials); vals=[]
    for comb in itertools.combinations(range(n),n//2):
        A=[st.mean([trials[i][c] for i in comb]) for c in cocs]
        B=[st.mean([trials[i][c] for i in range(n) if i not in comb]) for c in cocs]
        r=pear(A,B); vals.append(2*r/(1+r))
    return st.mean(vals)
files={'claude_sep23_orig':'ai_fire_influence_estimates.json','claude_sep23_pit':'ai_estimates_claude_pit_informed.json',
 'claude_sep30_orig':'ai_estimates_claude_baseline_rerun.json','claude_sep30_neutral':'ai_estimates_claude_neutral.json',
 'claude_nov5_named':'ai_estimates_claude_named_nov5.json','claude_nov5_anon':'ai_estimates_claude_anon_nov5.json',
 'gemini_sep_orig':'ai_estimates_gemini_baseline.json','gemini_sep_pit':'ai_estimates_gemini_pit_informed.json','gemini_sep30_neutral':'ai_estimates_gemini_neutral.json',
 'gemini_nov5_orig':'ai_estimates_gemini_baseline_nov6.json','gemini_nov5_neutral':'ai_estimates_gemini_neutral_nov6.json','gemini_nov5_anon':'ai_estimates_gemini_anon_neutral_nov6.json'}
out={}
obs=[truth[c] for c in cocs]; s=[S[c] for c in cocs]
grp={c:('lo' if S[c]<100 else 'mid' if S[c]<1000 else 'hi') for c in cocs}
print('n cocs',len(cocs),'observed mean',round(st.mean(obs),4),'rho obs~structures',round(spear(obs,s),3),'groups',{g:sum(1 for c in cocs if grp[c]==g) for g in('lo','mid','hi')})
for k,f in files.items():
    if f=='ai_fire_influence_estimates.json':
        d=json.load(open(D+f)); E={r['coc_number']:r for r in d['estimates']}
        per={c:E[c]['estimated_correlation_trials'] for c in cocs}
        trials=[{c:E[c]['estimated_correlation_trials'][i] for c in cocs} for i in range(10)]
        allvals=[v for c in E for v in E[c]['estimated_correlation_trials']]
    else:
        d,per,trials=load(f)
        allvals=[r['estimated_correlation'] for t in d['trials'] for r in t if r.get('estimated_correlation') is not None]
    ntr=len(trials); ncomplete=sum(1 for t in trials if all(c in t for c in cocs))
    est=[st.mean(per[c]) for c in cocs]
    gap=[e-o for e,o in zip(est,obs)]
    se=st.stdev(gap)/math.sqrt(len(gap))
    gg={g:st.mean([gap[i] for i,c in enumerate(cocs) if grp[c]==g]) for g in('lo','mid','hi')}
    hi=[gap[i] for i,c in enumerate(cocs) if grp[c]=='hi']
    out[k]=dict(n_trials=ntr,complete_trials=ncomplete,n_est_all44=len(allvals),n_neg_all44=sum(1 for v in allvals if v<0),
        mean=round(st.mean(est),4),gap=round(st.mean(gap),4),gap_se=round(se,4),rank_agree=round(spear(est,obs),3),
        rho_struct=round(spear(est,s),3),gaps={g:round(v,3) for g,v in gg.items()},p_hi=round(signflip_p(hi),4),
        split_half=round(split_half(trials),3) if ntr==10 else None, butte=round(st.mean(per['CA-519']),3),
        butte_rank=sorted(est,reverse=True).index(st.mean(per['CA-519']))+1, n_above=sum(1 for g in gap if g>0))
    print(k,out[k])

# paired comparisons
def _unused(a,b):
    A=[st.mean(load(files[a])[1][c]) if files[a]!='ai_fire_influence_estimates.json' else None for c in cocs]
for a,b in [('claude_sep30_orig','claude_sep30_neutral'),('claude_nov5_named','claude_nov5_anon'),('gemini_nov5_orig','gemini_nov5_neutral'),('gemini_nov5_neutral','gemini_nov5_anon'),('claude_sep30_neutral','claude_nov5_named'),('gemini_sep30_neutral','gemini_nov5_neutral')]:
    Pa=load(files[a])[1]; Pb=load(files[b])[1]
    dlt=[st.mean(Pb[c])-st.mean(Pa[c]) for c in cocs]
    print('PAIRED',b,'-',a,'mean',round(st.mean(dlt),4),'se',round(st.stdev(dlt)/math.sqrt(40),4),'lower',sum(x<0 for x in dlt),'higher',sum(x>0 for x in dlt),'rho_est',round(spear([st.mean(Pa[c]) for c in cocs],[st.mean(Pb[c]) for c in cocs]),3))
