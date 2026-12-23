
from pathlib import Path
import elpv_dataset

package_dir = Path(elpv_dataset.__file__).parent

print("Folder biblioteki:")
print(package_dir)

print("\nPliki związane z danymi:")
for path in package_dir.rglob("*"):
    if path.is_file():
        print(path.relative_to(package_dir))
