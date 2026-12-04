import zipfile, json, os, hashlib, sys
os.chdir(os.path.expanduser("~/vsrl/train"))
for f in sys.argv[1:]:
    if not os.path.exists(f):
        print(f"{f:32s} MISSING"); continue
    with zipfile.ZipFile(f) as z:
        d = json.loads(z.read("data"))
        h = hashlib.sha256(z.read("policy.pth")).hexdigest()[:10]
    print(f"{f:32s} num_timesteps {d.get('num_timesteps'):>12,}  policy {h}")
