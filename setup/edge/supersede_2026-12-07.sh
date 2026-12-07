import json, glob
old_opt = {p.split('/')[-2]: p.rsplit('/',1)[0] for p in glob.glob('/data/optimized/*/*/optimize.json') if json.load(open(p)).get('schema') != 3}
old_spl = {p.split('/')[-2]: p.rsplit('/',1)[0] for p in glob.glob('/data/splits/*/*/split.json') if json.load(open(p)).get('schema') != 3}
dep_cmp = {p.rsplit('/',1)[0]: json.load(open(p))['optimize_key'] for p in glob.glob('/data/compiled/*/*/compile.json') if json.load(open(p))['optimize_key'] in old_opt}
print('set -e')
for kind, dirs in (('optimized', old_opt.values()), ('splits', old_spl.values()), ('compiled', dep_cmp)):
    for d in sorted(dirs):
        model = d.split('/')[-2]
        print(f'mkdir -p /data/{kind}_superseded/{model} && mv {d} /data/{kind}_superseded/{model}/')
EOF
