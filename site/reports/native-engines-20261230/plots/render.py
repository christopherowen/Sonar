#!/usr/bin/env python3
"""Render the recorded report as a standalone SVG and a flat measurement CSV.

Run with Python and Matplotlib after results.json has been generated.
"""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'results.json'
data = json.loads(SOURCE.read_text())
rows = [dict(build=build['id'], source=build['source'], profile_state=build['profile_state'], boot=start['id'], **measurement)
        for build in data['builds'] for start in build['starts'] for measurement in start['measurements']]
fields = ['build', 'source', 'profile_state', 'boot', 'workload', 'tokens_s', 'joules_token',
          'throughput_ci95_pct', 'energy_ci95_pct', 'suite_sha256', 'step']
with (ROOT/'measurements.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
labels = {'native-base': 'FP32 control', 'native-bos': 'FP32 + BOS repair', 'fast': 'ds41-fast 0.21.0'}
for build in data['builds']:
    if build['profile_state'] == 'incomplete':
        labels[build['id']] += ' †'
    elif build['profile_state'] == 'complete_with_failed_checks':
        labels[build['id']] += ' *'
for column, (family, title) in enumerate([
    ('Fixed output', 'Fixed inputs · forced 512-token outputs'),
    ('Plain chat', 'Plain chat · natural end of response'),
]):
    for row, (metric, ylabel) in enumerate([('tokens_s', 'Output tokens / second'), ('joules_token', 'Joules / output token')]):
        axis = axes[row, column]
        for build in data['builds']:
            grouped = {}
            for item in rows:
                if item['build'] != build['id'] or not item['workload'].startswith(family) or item.get(metric) is None:
                    continue
                concurrency = int(re.search(r'C(\d+)$', item['workload']).group(1))
                grouped.setdefault(concurrency, []).append(item[metric])
            if not grouped:
                continue
            x = sorted(grouped)
            y = [statistics.mean(grouped[value]) for value in x]
            low = [mean-min(grouped[value]) for value, mean in zip(x, y)]
            high = [max(grouped[value])-mean for value, mean in zip(x, y)]
            axis.errorbar(x, y, yerr=[low, high], marker='o', capsize=4,
                          color=build['color'], label=labels[build['id']])
        axis.set(xlabel='Concurrent requests', ylabel=ylabel, xscale='log', ylim=(0, None))
        axis.set_xticks([1, 4, 8, 16, 32, 64], labels=['1', '4', '8', '16', '32', '64'])
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
        if row == 0:
            axis.set_title(title)
            axis.legend(frameon=False, loc='best')
figure.suptitle('Experimental native engine qualification · four DGX Sparks', fontsize=15)
digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
figure.supxlabel('Points: boot means; bars: observed boot range, not a confidence interval.\n'
                 'Energy: four onboard whole-system sensors, excludes AC losses. Reference parity is unestablished.\n'
                 + ('† Interrupted stress qualification; completed-step figures are descriptive. See the report.\n' if any(build['profile_state'] == 'incomplete' for build in data['builds']) else '')
                 + ('* Completed with failed checks; see the report and original run records.\n' if any(build['profile_state'] == 'complete_with_failed_checks' for build in data['builds']) else '')
                 + 'Report SHA-256: '+digest, fontsize=8)
figure.savefig(ROOT/'native-engines.svg', metadata={'Date': None, 'Description': 'Recorded native-engine throughput and energy; observed boot ranges.'})
print('Rendered native-engines.svg and measurements.csv from recorded results.json.')
