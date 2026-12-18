"""Compare the deployed 0.2 engine and the current worker, or run a paired study with Node."""
import argparse
import json
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory
from build_site import worker
from browser_data import model_inputs, lab_inputs

BASE='4a79b5c6aba99e9e32f351fa385af86701015a41'


def original():
    def historical(name):
        return check_output(['git','show',BASE+':web/'+name],text=True)
    return (historical('collision.js')+historical('sample.js')+
            'const INPUTS='+json.dumps(lab_inputs())+';\n'+
            'const engine=collisionEngine('+json.dumps(model_inputs())+');\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['speed','paired'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,choices=range(1,9),default=4)
    parser.add_argument('--count',type=int)
    args=parser.parse_args()
    count=args.count if args.count is not None else (512 if args.mode=='speed' else 8192)
    if not 1<=count<=65536:parser.error('count must be between 1 and 65536')
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        (folder/'current.cjs').write_text('const self={};\n'+worker()+
            '\nmodule.exports={INPUTS,sample,engine,batchRow,SOLVER_ID};\n')
        if args.mode=='speed':
            (folder/'old.cjs').write_text(original()+'module.exports={INPUTS,sample,engine};\n')
        run(['node','bench_browser.cjs',args.mode,str(dest),str(folder),
             str(args.workers),str(count),BASE],check=True)


if __name__=='__main__':main()
