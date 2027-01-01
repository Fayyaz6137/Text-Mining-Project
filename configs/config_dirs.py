import os
import shutil
from configs.config_paths_and_params import REMOVE_OLD_DIRS, CREATE_DIRS
from main import Fore, Style, init
from configs.config_logger import log_calls, print_log


@log_calls()
def clean_dirs():
    print(f"{Fore.CYAN}Removing Old Directories ... {Style.RESET_ALL}\n")

    for file in REMOVE_OLD_DIRS:
        if os.path.exists(file):
            if os.path.isfile(file):
                os.remove(file)

                print_log(f"{file} -- Removed")

            else:
                shutil.rmtree(file)

                print_log(f"{file} -- Removed")

    print(f"{Fore.GREEN}\n✓ Old Directories Removed \n")


@log_calls()
def create_dirs():
    print(f"{Fore.CYAN}Creating New Directories ... {Style.RESET_ALL}\n")

    for file in CREATE_DIRS:
        os.makedirs(file, exist_ok=True)

        print_log(f"{file} -- Created")

    print(f"{Fore.GREEN}\n✓ New Directories Created ")


@log_calls(True)
def config_dirs_main():
    print(f'\n{"─" * 200}')
    print(f'{" " * 55} {Fore.LIGHTGREEN_EX}1. SETTING UP DIRECTORIES {Style.RESET_ALL}')
    print(f'{"─" * 200}\n')

    clean_dirs()
    create_dirs()

    print(f'\n{Fore.LIGHTGREEN_EX}✓ DIRECTORIES ALL SET UP {Style.RESET_ALL} {"─" * 20}\n')
