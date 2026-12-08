from mmcv.runner.hooks import HOOKS, Hook


def _unwrap(model):
    """The mapper inside (MM)DataParallel / (MM)DistributedDataParallel (upstream unwrapped only the distributed
    wrappers, so a non-distributed run set keep_global_map on the wrapper, without effect)."""
    return model.module if hasattr(model, 'module') else model


@HOOKS.register_module()
class GlobalMapHook(Hook):
    """Clear Global Map memory after certain training iteration or at the last training iteration. 
    Turn off global map memory before certain training iteration.

    Args:
        interval (int): Checking interval (every k iterations).
            Default: 50.
        start_keep_global_map_iter (int): Start keeping global map after certain training iteration.
    """

    def __init__(self, interval=-1, eval_interval=-1, start_keep_global_map_iter=-1):
        self.interval = interval
        self.eval_interval = eval_interval
        self.start_keep_global_map_iter = start_keep_global_map_iter

    def before_train_iter(self, runner):
        if self.start_keep_global_map_iter < 0:
            return
        # set every iteration, not only at iteration 0 and at the start iteration: a run resumed in between kept the
        # model's default (True) from its first iteration, i.e. the global map before start_keep_global_map_iter
        model = _unwrap(runner.model)
        model.keep_global_map = runner.iter >= self.start_keep_global_map_iter

        if self.eval_interval <= 0:
            return
        
        if runner.iter == 0 or (runner.iter > 1 and runner.iter % self.eval_interval == 0):
            print("!DEBUG: clear global map memory in before_train_iter")
            model = _unwrap(runner.model)
            if model.map_builder != None:
                model.init_global_args()

    def after_train_iter(self, runner):
        if self.interval <= 0:
            return
        if self.every_n_iters(runner, self.interval) or self.is_last_iter(runner):
            print("!DEBUG: clear global map memory in after_train_iter")
            model = _unwrap(runner.model)
            if model.map_builder != None:
                model.init_global_args()
