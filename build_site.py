"""Package the browser solver and the standalone archive for /projects/origins."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from browser_data import model_inputs, lab_inputs
from browser_kernel import compile_polynomial
from build_view import template


def web(name):
    return Path('web',name).read_text()


def worker():
    # Keep the published model derived from the same pinned sources as the native build.
    def constant(name,values):
        return 'const '+name+'='+json.dumps(values,allow_nan=False,separators=(',',':'))+';\n'
    model=model_inputs()
    source=(web('collision.js')+web('sample.js')+compile_polynomial(model)+
            constant('MODEL',model)+constant('INPUTS',lab_inputs())+web('worker.js'))
    return source+constant('SOLVER_ID',hashlib.sha256(source.encode()).hexdigest()[:16])


def histories():
    data=lab_inputs()
    out={}
    for width,source in [(0,data),(2,data['pulse2'])]:
        time=source['time']
        prev=0.
        mean=0.
        for T,p in zip(source['T'],source['cdf']):
            mean+=T*(p-prev)
            prev=p
        # The chart alone uses rounded values. The sampler reads the full arrays.
        out[width]=dict(label='2 μs pulse' if width else 'Impulse',
            peak=max(source['T']),mean=mean,exposure=f"{source['crossings_kg']:.3g}",
            trace=[[round(t*1.e6,6),round(T,3)] for t,T in zip(time,source['T'])])
    return out


def build(dest):
    (dest/'study').mkdir(parents=True,exist_ok=True)
    styles=web('style.css')+web('lab.css')
    from planet_web import build_atmosphere
    build_atmosphere(dest,template,styles,web)
    (dest/'gas').mkdir(exist_ok=True)
    snapshot = Path('native/results/rich/view.json').read_text().strip()
    viewer = template('gas').replace('/*STYLE*/',styles+web('gas.css'))
    viewer = viewer.replace('/*CODE*/','const DATA='+snapshot+';\n'+web('gas.js'))
    (dest/'gas/index.html').write_text(viewer)
    live=template('lab').replace('/*STYLE*/',styles).replace('/*CODE*/',web('player.js')+web('lab.js'))
    (dest/'index.html').write_text(live)
    (dest/'batch').mkdir(exist_ok=True)
    inputs='const HISTORIES='+json.dumps(histories(),separators=(',',':'),allow_nan=False)+';\n'
    scripts=inputs+web('ensemble.js')+web('plots.js')+web('batch.js')
    batch=template('batch').replace('/*STYLE*/',styles+web('batch.css')).replace('/*CODE*/',scripts)
    (dest/'batch/index.html').write_text(batch)
    (dest/'worker.js').write_text(worker())
    copyfile('inputs/pes/LICENSE',dest/'LICENSE.txt')
    study=Path('Origins.html').read_text()
    study=study.replace('<div class="rightnote">3.9 Ga &nbsp; / &nbsp; EARTH</div>',
        '<a class="rightnote" style="display:block" href="/projects/origins">← Collision lab</a>')
    study=study.replace('Offline replay &nbsp;', 'Saved runs &nbsp;')
    (dest/'study/index.html').write_text(study)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    build(parser.parse_args().destination)
