"""Package the browser solver and the standalone archive for /projects/origins."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from browser_data import model_inputs, lab_inputs
from build_view import template


def web(name):
    return Path('web',name).read_text()


def worker():
    # Keep the published model derived from the same pinned sources as the native build.
    def constant(name,values):
        return 'const '+name+'='+json.dumps(values,allow_nan=False,separators=(',',':'))+';\n'
    return (web('collision.js')+web('sample.js')+constant('MODEL',model_inputs())+
            constant('INPUTS',lab_inputs())+web('worker.js'))


def build(dest):
    (dest/'study').mkdir(parents=True,exist_ok=True)
    styles=web('style.css')+web('lab.css')
    live=template('lab').replace('/*STYLE*/',styles).replace('/*CODE*/',web('player.js')+web('lab.js'))
    (dest/'index.html').write_text(live)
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
