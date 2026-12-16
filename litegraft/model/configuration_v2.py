"""Accept an existing Config object, YAML dictionary, or YAML filename."""
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace


SECTIONS = ('general_params', 'training_params', 'validation_params',
            'architecture_params', 'augmentation_params')


def load_model_config(source):
    if isinstance(source, (str, Path)):
        import yaml
        with open(source, encoding='utf-8') as stream:
            source = yaml.safe_load(stream)
        if not isinstance(source, Mapping):
            raise ValueError('The YAML file must contain a configuration mapping.')
    if isinstance(source, Mapping):
        if any(section in source for section in SECTIONS):
            # Same precedence as the supplied training Config class.
            values = {key: value for key, value in source.items() if key not in SECTIONS}
            for section in SECTIONS:
                block = source.get(section) or {}
                if not isinstance(block, Mapping):
                    raise ValueError(f'{section} must be a mapping.')
                values.update(block)
        else:
            values = dict(source)
    elif hasattr(source, '__dict__'):
        values = vars(source).copy()
    else:
        raise TypeError('Pass a Config/Namespace object, dictionary, or YAML path.')
    return SimpleNamespace(**values)
