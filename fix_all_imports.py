#!/usr/bin/env python3
# fix_all_imports.py - 批量修复所有文件的导入问题

import os
import sys

# 需要修复的文件列表
FILES_TO_FIX = [
    'FedAvg.py',
    'FLTrust.py',
    'FairFed.py',
    'Medium.py',
    'FairG.py',
    'FairCosG.py',
]

def fix_single_file(filepath):
    """修复单个文件的导入"""
    if not os.path.exists(filepath):
        print(f"⚠️  跳过（文件不存在）: {filepath}")
        return False
    
    print(f"\n处理文件: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    modified = False
    new_lines = []
    
    for i, line in enumerate(lines):
        # 检测错误的导入行
        if 'from data import' in line and 'algorithms' in line:
            print(f"  🔍 发现问题行 {i+1}: {line.strip()[:80]}...")
            
            # 替换为正确的导入
            correct_import = 'from data import A_PRIVILEGED, A_UNPRIVILEGED, SENSITIVE_COLUMN, test_loader, client_data_dict, X_test_tensor, y_test_tensor, sex_test_tensor, X_train_tensor, y_train_tensor, X_test, y_test, sex_test, scaler, categorical_columns, label_encoders, numerical_columns, train_df, test_df, server_df\n'
            new_lines.append(correct_import)
            modified = True
            print(f"  ✅ 已修复")
        
        # 删除导入 MLP（CelebA 不需要）
        elif 'from function import' in line and 'MLP' in line:
            print(f"  🔍 发现 MLP 导入行 {i+1}")
            # 删除 MLP
            new_line = line.replace(', MLP', '').replace(',MLP', '')
            new_lines.append(new_line)
            modified = True
            print(f"  ✅ 已删除 MLP 导入")
        
        else:
            new_lines.append(line)
    
    if modified:
        # 备份原文件
        backup_path = filepath + '.backup'
        with open(backup_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)
        print(f"  💾 已备份: {backup_path}")
        
        # 写入修复后的内容
        with open(filepath, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        print(f"  ✅ 已保存修复后的文件")
        return True
    else:
        print(f"  ✔️  无需修复")
        return False

def main():
    print("\n" + "="*70)
    print("🔧 批量修复所有文件的导入问题")
    print("="*70)
    
    fixed_count = 0
    skipped_count = 0
    
    for filename in FILES_TO_FIX:
        if fix_single_file(filename):
            fixed_count += 1
        else:
            if os.path.exists(filename):
                skipped_count += 1
    
    print("\n" + "="*70)
    print(f"✅ 修复完成！")
    print(f"   已修复: {fixed_count} 个文件")
    print(f"   已跳过: {skipped_count} 个文件")
    print("="*70)
    
    if fixed_count > 0:
        print("\n💡 提示: 原文件已备份为 .backup 后缀")
        print("\n🚀 现在可以运行: python run_table.py\n")

if __name__ == "__main__":
    main()