import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.config import load_watchlist
from src.main import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    config = load_watchlist()
    interval = config.get("schedule", {}).get("interval_minutes", 60)

    logger.info("Starting scheduler — running every %d minutes", interval)

    run_pipeline()

    scheduler = BlockingScheduler()
    scheduler.add_job(run_pipeline, IntervalTrigger(minutes=interval), id="sentiment_pipeline")
    scheduler.start()


if __name__ == "__main__":
    main()
