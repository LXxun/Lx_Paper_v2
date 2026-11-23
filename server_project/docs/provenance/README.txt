clean_maintenance.py为本地清洗代码的原样来源快照，不是服务器入口。
它依赖本地原目录布局、xlrd/openpyxl，并会生成CSV等完整清洗产物。
服务器使用scripts/verify_data.py验证当前交付子集；source_asset_map.json将原路径映射到18个按SHA保存的工作簿。
本次没有安装或修改Python环境。
