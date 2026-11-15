from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.edge.service import Service as EdgeService
import shutil
import os
import traceback

# 清除系统代理环境变量
for var in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    if var in os.environ:
        print(f"[INFO] Unsetting system proxy: {var}")
        os.environ.pop(var)

# 获取路径
driver_path = shutil.which("msedgedriver")
edge_path = shutil.which("microsoft-edge")

print("Driver path:", driver_path)
print("Browser path:", edge_path)

# 配置 Edge 启动参数
options = Options()
options.binary_location = edge_path
options.add_argument("--headless")
options.add_argument("--disable-gpu")
options.add_argument("--no-proxy-server")

# 启动 EdgeDriver 服务
service = EdgeService(
    executable_path=driver_path,
    log_path="/tmp/edgedriver.log"
)

try:
    print("[INFO] Launching Edge with proxy removed...")
    driver = webdriver.Edge(service=service, options=options)
    print("[SUCCESS] Edge browser launched successfully.")
    driver.quit()
except Exception as e:
    print("[ERROR] Failed to launch Edge:")
    traceback.print_exc()
    print("\nCheck EdgeDriver log at /tmp/edgedriver.log")
    os.system("tail -n 20 /tmp/edgedriver.log")
