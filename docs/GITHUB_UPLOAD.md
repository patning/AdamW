[English README](../README.md) | [中文 README](../README.zh-CN.md)

# Upload this code to GitHub / 上传到 GitHub

## English

Use the **contents of `reproducible_code/` as the repository root**. This puts `README.md`, `README.zh-CN.md`, `run_all.py`, and `docs/` at the top level on GitHub. The English README is the default, and both versions have language links at the top.

### 1. Create an empty GitHub repository

The repository [patning/AdamW](https://github.com/patning/AdamW) has already been created. If uploading your own copy, sign in to GitHub and select **New repository**. Choose Public to share the code publicly, or Private for restricted access. Leave the automatic README, `.gitignore`, and license initialization options unchecked for the first push. These steps follow [GitHub's existing-code upload instructions](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

### 2. Initialize and commit the local code

In Terminal on this Mac:

```bash
cd /Users/patricianing/Desktop/AdamW-Stoc/reproducible_code
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Add reproducible AdamW experiments and bilingual documentation"
```

The two inspection commands show what will be committed. The required CSV, JSON, and prediction-cache files, plus `docs/figures/`, belong in the repository. The default `output/` directory and `.venv/` are ignored. If you used `--output` with another directory inside this repository, add that directory to `.gitignore` before `git add .`.

If Git asks for an author identity, set it for this repository, then repeat the commit:

```bash
git config user.name "Your Name"
git config user.email "YOUR_GITHUB_COMMIT_EMAIL"
git commit -m "Add reproducible AdamW experiments and bilingual documentation"
```

### 3. Connect and upload

The commands below target `patning/AdamW`. Use your own repository URL if uploading a separate copy.

```bash
git remote add origin https://github.com/patning/AdamW.git
git remote -v
git push -u origin main
```

For HTTPS authentication, use a configured credential manager or a personal access token when Git prompts for a password; GitHub account passwords are not accepted for Git operations. See [GitHub authentication instructions](https://docs.github.com/en/get-started/git-basics/about-remote-repositories). Enter credentials through the authentication prompt, rather than placing them in the remote URL.

Refresh the repository page. Check that the English README appears, the 中文 link opens the Chinese version, and both research-highlight images display.

### 4. Upload later changes

From the same repository directory:

```bash
git add .
git diff --cached --stat
git commit -m "Update documentation and experiments"
git push
```

## 中文

请将 **`reproducible_code/` 目录中的内容作为 GitHub 仓库根目录**。这样，`README.md`、`README.zh-CN.md`、`run_all.py` 和 `docs/` 会出现在仓库顶层；首页默认展示英文 README，顶部链接可切换到中文。

1. 仓库 [patning/AdamW](https://github.com/patning/AdamW) 已创建。如果上传自己的副本，请登录 GitHub 创建一个空仓库，并选择 Public（公开）或 Private（私有）。首次推送前，不要勾选自动创建 README、`.gitignore` 或许可证文件。
2. 在本机终端执行上方第 2 步的命令，从 `/Users/patricianing/Desktop/AdamW-Stoc/reproducible_code` 初始化 Git 并提交。提交前查看待上传文件；默认输出目录和虚拟环境已由 `.gitignore` 排除。若在仓库内使用了其他输出目录，先将它加入 `.gitignore`。若 Git 要求作者信息，设置姓名和提交邮箱后重新提交。
3. 上方第 3 步的命令已使用 `patning/AdamW` 的仓库地址；上传自己的副本时，请改用自己的仓库地址。使用凭据管理器或个人访问令牌完成 HTTPS 身份验证，不能使用 GitHub 登录密码进行 Git 推送。请在身份验证提示中输入凭据，不要将其写入远程仓库地址。
4. 刷新 GitHub 仓库页面，确认首页 README、中英文切换链接及两幅研究亮点插图均正常显示。后续修改使用第 4 步的命令提交并推送即可。
