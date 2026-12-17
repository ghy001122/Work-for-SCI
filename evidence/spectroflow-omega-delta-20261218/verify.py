from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'work/spectroflow_omega/continuation_delta/review_tools'))
from validate import main
if __name__=='__main__':main()
