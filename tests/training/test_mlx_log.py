from codemix.training.mlx_log import parse_training_log, strip_ansi

# Captured from mlx-lm 0.32.2's TrainUI writing to a pipe (colours included).
LOG_0_32 = (
    "Loading pretrained model\n"
    "Trainable parameters: 0.371% (11.469M/3085.939M)\n"
    "  \x1b[1miter   train_loss     tok/s     tokens\x1b[0m\n"
    "  \x1b[38;5;244m   1\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m2.346\x1b[0m    "
    "\x1b[38;5;244m3.21s\x1b[0m\n"
    "  \x1b[38;5;244m  10\x1b[0m    \x1b[1;32m1.234 ▼\x1b[0m    \x1b[1m1,234\x1b[0m    "
    "\x1b[38;5;244m 12.3k\x1b[0m\n"
    "[WARNING] Some sequences are longer than 2048 tokens. The longest sentence 2100 will be "
    "truncated to 2048. Consider pre-splitting your data to save memory.\n"
    "  \x1b[38;5;244m  20\x1b[0m    \x1b[1;33m1.500 ▲\x1b[0m    \x1b[1m  999\x1b[0m    "
    "\x1b[38;5;244m 22.3k\x1b[0m\n"
    "  \x1b[38;5;244m  20\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m1.111\x1b[0m    "
    "\x1b[38;5;244m2.00s\x1b[0m\n"
    "  \x1b[38;5;244m  30\x1b[0m    \x1b[1;33mnan ▲\x1b[0m    \x1b[1m  999\x1b[0m    "
    "\x1b[38;5;244m 32.3k\x1b[0m\n"
    "  \x1b[1;32msave\x1b[0m  \x1b[38;5;244m0000020_adapters.safetensors\x1b[0m\n"
    "\x1b[1;34mtrain\x1b[0m \x1b[34m━━━━━━━━\x1b[0m \x1b[1;34m100%\x1b[0m\n"
    "Testing\n"
    "Test loss 1.050, Test ppl 2.858.\n"
)

LOG_OLD = """\
Iter 1: Val loss 2.900, Val took 10.500s
Iter 10: Train loss 2.100, Learning Rate 1.000e-04, It/sec 0.500, Tokens/sec 812.300, \
Trained Tokens 16000, Peak mem 9.100 GB
Iter 100: Val loss 1.400, Val took 9.900s
Iter 100: Saved adapter weights to m/adapters.safetensors and m/0000100_adapters.safetensors.
Test loss 1.300, Test ppl 3.669.
"""


def test_parses_mlx_lm_0_32_table_output() -> None:
    log = parse_training_log(LOG_0_32)
    assert [(p.iteration, p.loss, p.tokens_per_s) for p in log.train] == [
        (10, 1.234, 1234.0),
        (20, 1.5, 999.0),
    ]
    assert [(p.iteration, p.loss, p.seconds) for p in log.val] == [
        (1, 2.346, 3.21),
        (20, 1.111, 2.0),
    ]
    assert (log.test_loss, log.test_ppl) == (1.05, 2.858)
    assert log.trainable == "0.371% (11.469M/3085.939M)"
    assert log.checkpoints == ("0000020_adapters.safetensors",)
    assert log.truncation_warnings == 1 and log.nan_losses == 1
    assert log.final_train_loss == 1.5
    assert log.best_val is not None and log.best_val.iteration == 20


def test_parses_pre_0_31_iter_lines() -> None:
    log = parse_training_log(LOG_OLD)
    assert [(p.iteration, p.loss, p.tokens_per_s) for p in log.train] == [(10, 2.1, 812.3)]
    assert [(p.iteration, p.loss) for p in log.val] == [(1, 2.9), (100, 1.4)]
    assert log.checkpoints == ("m/0000100_adapters.safetensors",)
    assert log.test_loss == 1.3


def test_unrelated_output_gives_an_empty_log() -> None:
    log = parse_training_log("Loading datasets\nTraining\n")
    assert log.train == () and log.val == () and log.best_val is None
    assert log.model_validate_json(log.model_dump_json()) == log


def test_strip_ansi() -> None:
    assert strip_ansi("\x1b[1;32m1.234\x1b[0m") == "1.234"
