from abc import ABC, abstractmethod
import threading
import sys


class BaseWorker(ABC):
    """
    Base class for threaded workers.
    Runs processing in a background thread.
    """

    def __init__(self):
        self.condition = threading.Condition()
        self.result = None
        self.result_id = 0
        self.running = True
        self.error = None

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        try:
            while self.running:
                result = self._process()
                self._publish(result)
        except Exception:
            self.running = False
            self.error = sys.exc_info()
            with self.condition:
                self.condition.notify_all()

    @abstractmethod
    def _process(self):
        pass  # Worker processing step.

    def _publish(self, result):
        with self.condition:
            self.result = result
            self.result_id += 1
            self.condition.notify_all()

    def terminate(self):
        self.running = False
        self.error = sys.exc_info()
        with self.condition:
            self.condition.notify_all()
        if hasattr(self, "thread"):
            if threading.current_thread() is not self.thread:
                self.thread.join()

    def check_error(self):
        if self.error:
            _, exc, tb = self.error
            raise exc.with_traceback(tb)

    def get_latest(self):
        with self.condition:
            return self.result

    def get_reader(self, copy_result: bool = True):
        return BaseReader(self, copy_result=copy_result)


class BaseReader:
    """
    Blocking reader for worker results.
    Waits until a new result is published.
    """

    def __init__(self, worker: BaseWorker, copy_result: bool = True):
        self.worker = worker
        self.copy_result = copy_result
        self.last_id = 0

    def get_result(self):
        with self.worker.condition:
            self.worker.condition.wait_for(
                lambda: self.worker.result_id != self.last_id or not self.worker.running
            )
            if self.worker.result is None:
                self.worker.check_error()
                raise RuntimeError("Worker stopped before publishing a result.")
            self.last_id = self.worker.result_id
            if self.copy_result:
                return self.worker.result.copy()
            return self.worker.result
