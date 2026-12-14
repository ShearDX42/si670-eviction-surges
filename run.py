import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['download', 'prepare', 'features', 'experiments', 'plots', 'ranking', 'all'])
    args = p.parse_args()
    from eviction import data
    if args.stage in ['download', 'all']:
        data.download()
    if args.stage in ['prepare', 'all']:
        data.prepare()
    if args.stage in ['features', 'all']:
        from eviction.features import save_features
        save_features()
    if args.stage in ['experiments', 'all']:
        from eviction.experiments import run_experiments
        run_experiments()
    if args.stage in ['ranking', 'all']:
        from improve_ranking import main as run_ranking
        run_ranking()
    if args.stage in ['plots', 'all']:
        from eviction.plots import make_plots
        make_plots()


if __name__ == '__main__':
    main()
