"""Read-only candidate-file gate. Reports locations, never secret values."""
import argparse,hashlib,io,json,os,re,subprocess
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--manifest',type=Path);p.add_argument('--staged',action='store_true');a=p.parse_args();root=a.root.resolve()
    cmd=['git','-C',str(root),'ls-files','-z']+(['--cached'] if a.staged else ['--cached','--others','--exclude-standard'])
    paths=sorted(set(x.decode() for x in subprocess.check_output(cmd).split(b'\0') if x))
    if not a.staged:
        paths=[name for name in paths if (root/name).exists() or (root/name).is_symlink()]
    staged={}
    if a.staged:
        entries=[]
        raw=subprocess.check_output(['git','-C',str(root),'ls-files','--stage','-z'])
        for item in raw.split(b'\0'):
            if not item:continue
            meta,name=item.split(b'\t',1);mode,oid,stage=meta.split()
            if stage!=b'0':raise SystemExit('Unmerged index entry')
            if mode==b'160000':raise SystemExit('Submodules must be materialized as reviewed source')
            entries.append((name.decode(),mode,oid))
        blobs=io.BytesIO(subprocess.check_output(['git','-C',str(root),'cat-file','--batch'],input=b''.join(oid+b'\n' for _,_,oid in entries)))
        for name,mode,oid in entries:
            header=blobs.readline().split()
            if len(header)!=3 or header[0]!=oid or header[1]!=b'blob':raise SystemExit('Invalid index blob')
            data=blobs.read(int(header[2]))
            if blobs.read(1)!=b'\n':raise SystemExit('Truncated index blob')
            staged[name]=(mode,data)
    token_prefixes=['gh'+x+'_' for x in ['p','o','u','s','r']]+['github'+'_pat_','h'+'f_','s'+'k-']
    rules={
      'credential_prefix':r'(?:'+ '|'.join(re.escape(x) for x in token_prefixes)+r')[A-Za-z0-9_-]{16,}',
      'cloud_credential':r'\b(?:AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{20,})\b',
      'private_key':r'-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
      'ssh_public_key':r'\b(?:ssh-rsa|ssh-ed25519|ecdsa-sha2-\S+)\s+[A-Za-z0-9+/]{20,}={0,3}',
      'private_path':r'/(?:data/(?:home|run\d+|apps)|home|mnt/home)/[^\s"\x27<>]+',
      'internal_ip':r'(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])',
      'cluster_host':r'(?i)\b(?:gxn\d+|d\dn\d+a\d+g\d+|ln0[12])\b',
      'cluster_interface':r'\b(?:mlx5_\d+|bond\d+)\b(?!\.\d)',
      'windows_user_path':r'(?i)\b[A-Z]:[\\/]Users[\\/][^\s"\x27<>]+',
      'credential_url':r'https?://[^\s/"\x27:@]+:[^\s/"\x27@]+@',
      'github_credential_url':r'https?://[^\s/"\x27@]+@github\.com(?:/|\b)',
      'email':r'[a-z0-9][a-z0-9._+%-]*@[a-z0-9][a-z0-9.-]*\.[a-z]{2,}',
      'internal_prefix':r'(?:'+'t'+'xj|sc'+'yb)',
      'venue':r'\b'+'ip'+'dps'+r'\b',
      'password_assignment':r'(?i)\b(?:password|passwd|secret|api_key|access_token)\s*[=:]\s*["\x27][^"\x27\s]{8,}["\x27]'
    }
    private_markers=[x for x in os.environ.get('SUITE_PRIVATE_MARKERS','').split(',') if x]
    if private_markers:rules['private_identity']='(?i)(?:'+'|'.join(re.escape(x) for x in private_markers)+')'
    issues=[];manifest=[];total=0
    for name in paths:
        file=root/name
        if a.staged:
            mode,data=staged[name]
            if mode==b'120000':
                target=data.decode('utf-8')
                try:(file.parent/target).resolve().relative_to(root)
                except ValueError:issues.append(dict(file=name,rule='external_symlink'))
        elif file.is_symlink():
            try:file.resolve().relative_to(root)
            except ValueError:issues.append(dict(file=name,rule='external_symlink'))
            data=os.readlink(file).encode()
        else:data=file.read_bytes()
        total+=len(data);manifest.append(dict(file=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        if len(data)>10_000_000:issues.append(dict(file=name,rule='file_over_10MB'))
        if re.search(r'(^|/)(build|data|datasets|weights|checkpoints|venv)(/|$)|\.(?:so(?:\..*)?|a|o|bin|pt|safetensors|ckpt|parquet|idx|jsonl)$',name):issues.append(dict(file=name,rule='forbidden_artifact'))
        try:text=data.decode('utf-8')
        except UnicodeDecodeError:issues.append(dict(file=name,rule='non_text_file'));continue
        for rule,pattern in rules.items():
            if re.search(pattern,name,re.I):issues.append(dict(file=name,rule=rule+'_in_path'))
            for match in re.finditer(pattern,text,re.I):
                lineno=text[:match.start()].count('\n')+1;line=text.splitlines()[lineno-1]
                # An exported NVIDIA package version looks like an RFC1918 address.
                if rule=='internal_ip' and name in ['env/requirements_lock.txt','env/source_environment.json'] and 'nvidia-curand-cu12' in line and ('10'+'.3.9.55') in line:continue
                issues.append(dict(file=name,line=lineno,rule=rule))
        if Path(name).parts[0]!='rebuttal_h20' and re.search(r'loomrt|coccl|rebuttal',Path(name).parts[0],re.I):
            issues.append(dict(file=name,rule='top_level_name'))
        if Path(name).name.lower().startswith('readme'):
            heading=next((line for line in text.splitlines() if line.startswith('# ')),'')
            if re.search('loomrt|rebuttal',heading,re.I):
                issues.append(dict(file=name,rule='public_heading'))
    if total>60_000_000:issues.append(dict(rule='repository_over_60MB'))
    largest=max(manifest,key=lambda row:row['bytes'],default=None)
    result=dict(files=len(paths),bytes=total,largest_file=largest,issues=issues,passed=not issues)
    print(json.dumps(result,indent=2))
    if a.manifest:a.manifest.write_text(json.dumps(dict(**result,manifest=manifest),indent=2)+'\n')
    raise SystemExit(bool(issues))
if __name__=='__main__':main()
