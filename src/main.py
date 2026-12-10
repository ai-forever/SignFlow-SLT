from sl_translator import SLTTranslator
from utils.config import load_config

def main():
    config = load_config('config.yaml')
    slt_translator = SLTTranslator(config)
    translation = slt_translator.translate(config.video_file)
    print(translation)
    return translation

if __name__ == "__main__":
    main()