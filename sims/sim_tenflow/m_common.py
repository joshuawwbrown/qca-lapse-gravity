"""Shared output helper (copied from sim_composite/l_common.py): every test prints through Report, which also writes
results/<name>.txt and .json."""
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')


class Report:
    def __init__(self, name):
        self.name, self.lines, self.data, self.t0, self.checks = name, [], {}, time.time(), []

    def say(self, s=''):
        print(s, flush=True)
        self.lines.append(s)

    def check(self, label, ok, who='plan'):
        """record one pre-registered comparison (who = 'plan' or 'mine'); returns the text to print"""
        self.checks.append((label, bool(ok), who))
        return 'as registered' if ok else 'NOT as registered'

    def close(self):
        self.data['checks'] = [dict(label=l, as_registered=o, registered_by=w) for l, o, w in self.checks]
        self.data['runtime_s'] = time.time() - self.t0
        n_ok = sum(o for _l, o, _w in self.checks)
        self.say(f"\n{self.name}: {n_ok} of {len(self.checks)} registered comparisons as registered; not: "
                 + ('; '.join(f'{l} [{w}]' for l, o, w in self.checks if not o) or 'none') + f"   (runtime {self.data['runtime_s']:.0f} s)")
        with open(os.path.join(RES, self.name + '.json'), 'w') as f:
            json.dump(self.data, f, indent=1, default=float)
        with open(os.path.join(RES, self.name + '.txt'), 'w') as f:
            f.write('\n'.join(self.lines) + '\n')
