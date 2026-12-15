"""AI-assisted packager for the reviewed A report. No network actions."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report/member_a'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT).decode('utf8').strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(output):
    """Use committed source plus the audited PDF, excluding local compilation caches."""
    assert git('branch', '--show-current') == 'a/probe-ext'
    assert not git('status', '--porcelain', '--untracked-files=no'), 'Commit reviewed changes before packaging'
    validation = json.loads((REPORT / 'provenance/validation.json').read_text(encoding='utf8'))
    assert validation['latex_compilation'].startswith('passed_')
    output.mkdir(parents=True, exist_ok=True)
    commit = git('rev-parse', 'HEAD')
    files = git('ls-files', '--', 'report/member_a', 'scripts/build_member_a_report.py',
                'scripts/audit_member_a.py', 'scripts/package_member_a_report.py').splitlines()
    assert files and all('/build/' not in name for name in files)
    manifest = dict(report_commit=commit, result_base_commit=validation['result_base_commit'],
                    preregistration_commit='bef9e88', branch='a/probe-ext',
                    release_tag='a-report-sections-v1', scientific_status=validation['scientific_status'],
                    files={name: sha(ROOT / name) for name in files},
                    preview_pages=11, a_body_pages=4, whole_team_page_limit='Check after merging')
    archive = output / 'A_report_sections_v1.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(ROOT / name, name)
        z.writestr('A_report_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    # Check every archived member against the committed source hashes.
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name, digest in manifest['files'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
    manifest['archive'] = archive.name
    manifest['archive_sha256'] = sha(archive)
    (output / 'A_report_sections_v1_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    Path(str(archive) + '.sha256').write_text(f"{sha(archive)}  {archive.name}\n", encoding='ascii')
    shutil.copyfile(REPORT / 'a_preview.pdf', output / 'A_report_preview.pdf')
    notes = f'''# A 中文报告分节 v1

报告提交 `{commit}`，实验结果冻结 `{validation['result_base_commit']}`，登记 `bef9e88`。
包含第 2 章、3.2、4.1、4.2、4.6 和附录的分节源码，16 条 BibTeX 记录、图表与 A-only 预览。
正文和图表 4 页，参考文献 1 页，附录 6 页。全组 8 页正文限制须 B 合稿后重查。
S5 控制未通过，报告已披露，交付完成不表示科学控制通过。
将压缩包按原路径解压至实验结果仓库；合稿方法见 `report/member_a/README.md`。
该报告包不重复打包已核验的 16 份 U1 分数，也不改动其文件。
'''
    (output / 'A_report_release_notes.md').write_text(notes, encoding='utf8')
    message = f'''【A → B、C】中文报告分节交接

报告分支 a/probe-ext，报告提交 {commit}；实验结果仍冻结 b2d0c72，补充对照登记 bef9e88。
上传成功后的 Release 地址 https://github.com/huangama448/agentpen-caf-a/releases/tag/a-report-sections-v1

已按分工完成第 2 章、3.2、4.1、4.2、4.6 和附录。压缩包 A_report_sections_v1.zip 解压到仓库根目录，按 report/member_a/README.md 合并六份分节源文件及 references_a.bib。13 篇用于相关工作，全部 16 条引用已核对原文或出版来源，并附 reference_audit.md。图表均由冻结结果生成。

4.2 已分开写独立复验与重训，保留 CN flip 两种结论及其适用口径。正文明确披露 S5 未通过、新旧集时期重叠、旧集非全新留出集、U1 平均概率与 A 主表平均 AUROC 的差别，以及 A5 CN 标签未变。未代写尚待 B/C 整合的固定预算、系统成本或下游结论。

附录包含完整 144 行 Holm 表、A5、12 组 S5、迁移明细、环境与复现命令、四个真实 AI 使用案例和分工提交记录。已重算 8 组复验、48 组主表/验证记录、4 组表面与 GTE 对照、8 组迁移，并复核 Holm、16 份 U1 和 336 个冻结结果文件哈希。

A-only 预览共 11 页，其中正文连同图表 4 页、参考文献 1 页、附录 6 页，已通过 XeLaTeX/BibTeX 编译。B 合稿时请统一编号，保留正文限制说明，并重新检查全组正文不超过 8 页；如需腾挪，可将学习曲线移至附录。成员姓名、全组提交清单、B/C 的 AI 使用和人工审阅记录仍请各自补充。

交付包 SHA256 {sha(archive)}
'''
    (output / 'A_report_message_to_B.txt').write_text(message, encoding='utf8')
    print(json.dumps({k: manifest[k] for k in ['report_commit', 'archive', 'archive_sha256',
                                              'scientific_status']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    package(parser.parse_args().output.resolve())
