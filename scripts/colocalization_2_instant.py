"""Run InSTAnT 1.2.1 on an exported section. Use an environment with InSTAnT installed.

    python scripts/colocalization_2_instant.py work/colocalization/GSM9730462 THREADS
"""
import sys

if __name__ == '__main__':
    from InSTAnT import Instant
    stem, threads = sys.argv[1], int(sys.argv[2])
    run = Instant(distance_threshold=1., threads=threads, precision_mode='high')
    run.load_preprocessed_data(data=f'{stem}_instant.csv')
    run.run_ProximalPairs3D(distance_threshold=1., min_genecount=20)
    # The last step of version 1.2.1 writes a spreadsheet and can fail. The p values are written before it.
    run.run_GlobalColocalization(high_precision=False, alpha_cellwise=.05, glob_coloc_name=f'{stem}_instant_p.csv',
                                 exp_coloc_name=f'{stem}_instant_expected.csv', unstacked_pvals_name=f'{stem}_instant_pairs.csv')
