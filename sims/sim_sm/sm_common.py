"""Shared output helper: every test prints through Report, which also writes results/<name>.txt and .json."""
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

    def check(self, label, ok):
        """record one pre-registered comparison; returns the text to print"""
        self.checks.append((label, bool(ok)))
        return 'as registered' if ok else 'NOT as registered'

    def close(self):
        self.data['checks'] = [dict(label=l, as_registered=o) for l, o in self.checks]
        self.data['runtime_s'] = time.time() - self.t0
        n_ok = sum(o for _l, o in self.checks)
        self.say(f"\n{self.name}: {n_ok} of {len(self.checks)} registered comparisons as registered; not: "
                 + ('; '.join(l for l, o in self.checks if not o) or 'none') + f"   (runtime {self.data['runtime_s']:.0f} s)")
        with open(os.path.join(RES, self.name + '.json'), 'w') as f:
            json.dump(self.data, f, indent=1, default=float)
        with open(os.path.join(RES, self.name + '.txt'), 'w') as f:
            f.write('\n'.join(self.lines) + '\n')
