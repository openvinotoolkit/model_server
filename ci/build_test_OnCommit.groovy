def image_build_needed = "false"
def win_image_build_needed = "false"
def client_test_needed = "false"
def functional_tests_changed = "false"
def export_models_changed = "false"
def test_doc_files_linux = ""
def test_doc_files_windows = ""
def shortCommit = ""
def agent_name_windows = ""
def test_agent_windows = "ovms_win_ptl"
def agent_name_linux = ""
def test_agent_linux = "ovms_ptl"
def disable_doc_tests_linux = false
def disable_doc_tests_windows = false
def validation_branch = "develop"

def withGithubStageStatus = { String context, String stageName, Closure body ->
  if (env.CHANGE_ID) {
    githubNotify context: context, status: 'PENDING', description: "${stageName} started"
  }
  try {
    body.call()
    if (env.CHANGE_ID) {
      githubNotify context: context, status: 'SUCCESS', description: "${stageName} passed"
    }
  } catch (org.jenkinsci.plugins.workflow.steps.FlowInterruptedException ex) {
    if (env.CHANGE_ID) {
      githubNotify context: context, status: 'ERROR', description: "${stageName} aborted"
    }
    throw ex
  } catch (Exception ex) {
    if (env.CHANGE_ID) {
      githubNotify context: context, status: 'FAILURE', description: "${stageName} failed"
    }
    throw ex
  }
}

// Documentation test commit message overrides:
//
// Disable tests:
//   [disable_doc_tests_linux]              - Skip the Linux documentation tests stage
//   [disable_doc_tests_windows]            - Skip the Windows documentation tests stage
//
// Override agent node:
//   [test_agent_linux=<node>]          - Run Linux doc tests on <node> (default: ovms_ptl)
//   [test_agent_windows=<node>]        - Run Windows doc tests on <node> (default: ovms_win_ptl)
//   example: [test_agent_windows=ovms_win_ptl]
//
// Select changed files (space-separated):
//   [test_doc_files_linux=<files>]      - Test a subset of selected Markdown pages (Linux)
//   [test_doc_files_windows=<files>]    - Test a subset of selected Markdown pages (Windows)
//   example: [test_doc_files_linux=demos/continuous_batching/README.md demos/audio/README.md]
//
// Override validation branch:
//   [validation_branch=<branch>]       - Use <branch> instead of default 'develop' for test repo checkout
//

pipeline {
    agent none
    parameters {
      string(name: 'DOC_TEST_OVMS_BINARY', defaultValue: '', description: 'Optional extracted OVMS package directory on the Windows documentation test node')
    }
    options {
      timeout(time: 16, unit: 'HOURS')
    }
    stages {
        stage('Approve fork PR') {
          when {
            expression { env.CHANGE_ID && env.CHANGE_FORK }
          }
          steps {
            input message: "Approve build for fork PR #${env.CHANGE_ID}?",
                  ok: 'Approve'
          }
        }
        stage('Configure') {
          agent {
            label 'ovmsbuilder'
          }
          steps {
            script {
              timeout(time: 20, unit: 'MINUTES') {
              withGithubStageStatus('jenkins/oncommit/configure', 'Configure') {
              println "BUILD CAUSE ONCOMMIT: ${currentBuild.getBuildCauses()}"
              agent_name_linux = env.NODE_NAME
              println "Running on NODE = ${env.NODE_NAME}"

              shortCommit = sh(returnStdout: true, script: "git log -n 1 --pretty=format:'%h'").trim()
              echo shortCommit
              echo sh(script: 'env|sort', returnStdout: true)
              def git_diff = ""
              def diffBase = ""
              if (env.CHANGE_ID){ // PR - check changes between target branch
                withCredentials([usernamePassword(credentialsId: 'workflow_lab_mediapipe', usernameVariable: 'GIT_USERNAME', passwordVariable: 'TOKEN')]) {
                  sh 'git fetch https://${GIT_USERNAME}:${TOKEN}@github.com/openvinotoolkit/model_server.git ${CHANGE_TARGET}'
                }
                diffBase = sh(script: 'git merge-base FETCH_HEAD HEAD', returnStdout: true).trim()
                git_diff = sh (script: "git diff --name-only ${diffBase}", returnStdout: true).trim()
                println("git diff:\n${git_diff}")
              } else {  // branches without PR - check changes in last commit
                diffBase = 'HEAD^'
                git_diff = sh (script: "git diff --name-only HEAD^..HEAD", returnStdout: true).trim()
              }

                def composerInputs = /(?m)^(compose\.py|prepare_llm_models\.sh|install_ubuntu_(gpu_drivers|level_zero_loader)\.sh|tests\/functional\/(docker_compose_demo_probe\.py|test_docker_compose\.py|fixtures\/docker_compose\.py|utils\/ports\.py))$|^(tests\/docker_compose_fixtures|tools\/docker_image_composer)\//
                if ((git_diff =~ /src|third_party|external|(\n|^)Dockerfile|(\n|^)Makefile|\.c|\.h|\.bazel|\.bzl|\.groovy|BUILD|create_package\.sh|WORKSPACE|(\n|^)run_unit_tests\.sh|versions\.mk/) ||
                  (git_diff =~ composerInputs)) {
                  image_build_needed = "true"
              }
              if (git_diff =~ /(\n|^)client/) {
                  client_test_needed = "true"
              }
              if (git_diff =~ /(\n|^)(tests\/functional|tests\/requirements\.txt)/) {
                  functional_tests_changed = "true"
              }
              if (git_diff =~ /(\n|^)(demos\/common\/export_models\/|prepare_llm_models\.sh$)/) {
                  export_models_changed = "true"
              }
              if (git_diff =~ /src|third_party|external|ci|test_install_ovms_service_windows\\.py|\.c|\.h|\.bazel|\.bzl|BUILD|versions\.mk|WORKSPACE|\.bat|\.groovy/) {
                  win_image_build_needed = "true"
              }

              // Override flags from commit message, e.g. [disable_doc_tests_linux]
              def commitMsg = sh(returnStdout: true, script: "git log -1 --pretty=format:'%B'").trim()
              if (commitMsg =~ /\[disable_doc_tests_linux\]/) {
                  disable_doc_tests_linux = true
                  println "Commit override: disable_doc_tests_linux = true"
              }
              if (commitMsg =~ /\[disable_doc_tests_windows\]/) {
                  disable_doc_tests_windows = true
                  println "Commit override: disable_doc_tests_windows = true"
              }
              def agentLinuxDocMatcher = (commitMsg =~ /\[test_agent_linux=([^\]]+)\]/)
              def agentLinuxDocValue = agentLinuxDocMatcher ? agentLinuxDocMatcher[0][1] : null
              agentLinuxDocMatcher = null // Matcher is not serializable; null it before CPS checkpoint
              if (agentLinuxDocValue) {
                  if (!(agentLinuxDocValue ==~ /[a-zA-Z0-9_-]+/)) {
                      error "Invalid test_agent_linux override: '${agentLinuxDocValue}'. Only alphanumeric, hyphens and underscores allowed."
                  }
                  test_agent_linux = agentLinuxDocValue
                  println "Commit override: test_agent_linux = ${test_agent_linux}"
              }
              def agentWindowsDocMatcher = (commitMsg =~ /\[test_agent_windows=([^\]]+)\]/)
              def agentWindowsDocValue = agentWindowsDocMatcher ? agentWindowsDocMatcher[0][1] : null
              agentWindowsDocMatcher = null // Matcher is not serializable; null it before CPS checkpoint
              if (agentWindowsDocValue) {
                  if (!(agentWindowsDocValue ==~ /[a-zA-Z0-9_-]+/)) {
                      error "Invalid test_agent_windows override: '${agentWindowsDocValue}'. Only alphanumeric, hyphens and underscores allowed."
                  }
                  test_agent_windows = agentWindowsDocValue
                  println "Commit override: test_agent_windows = ${test_agent_windows}"
              }
              def validationBranchMatcher = (commitMsg =~ /\[validation_branch=([^\]]+)\]/)
              def validationBranchValue = validationBranchMatcher ? validationBranchMatcher[0][1] : null
              validationBranchMatcher = null // Matcher is not serializable; null it before CPS checkpoint
              if (validationBranchValue) {
                  if (!(validationBranchValue ==~ /[a-zA-Z0-9_\/.\-]+/)) {
                      error "Invalid validation_branch override: '${validationBranchValue}'. Only alphanumeric, hyphens, underscores, dots and slashes allowed."
                  }
                  validation_branch = validationBranchValue
                  println "Commit override: validation_branch = ${validation_branch}"
              }
                def changedDocFiles = ''
                withEnv(["DOC_CHANGED_FILES=${git_diff}"]) {
                  changedDocFiles = sh(script: 'printf "%s\\n" "$DOC_CHANGED_FILES" | ./ci/check_md_code_changes.sh linux', returnStdout: true).trim()
                }
              def changedDocPaths = changedDocFiles ? changedDocFiles.split('\n').toList() : []
                changedDocPaths.each { entry ->
                  if (!(entry ==~ /[a-zA-Z0-9_\/.\-]+\.md/)) {
                    error "Invalid changed documentation path: '${entry}'. Must be a .md file path with no special characters."
                  }
                }
              def docChangedFilesLinuxMatcher = (commitMsg =~ /\[test_doc_files_linux=([^\]]+)\]/)
              def docChangedFilesLinuxValue = docChangedFilesLinuxMatcher ? docChangedFilesLinuxMatcher[0][1] : null
              docChangedFilesLinuxMatcher = null // Matcher is not serializable; null it before CPS checkpoint
              if (docChangedFilesLinuxValue) {
                  // Validate each entry is a safe .md path (no shell metacharacters)
                  docChangedFilesLinuxValue.split(' ').each { entry ->
                      if (!(entry ==~ /[a-zA-Z0-9_\/.\-]+\.md/)) {
                          error "Invalid test_doc_files_linux entry: '${entry}'. Must be a .md file path with no special characters."
                      }
                        if (!changedDocPaths.contains(entry)) {
                          error "Invalid test_doc_files_linux entry: '${entry}' is not a selected documentation page."
                        }
                  }
                  test_doc_files_linux = docChangedFilesLinuxValue.replaceAll(' ', '\n')
                  println "Commit override: test_doc_files_linux = ${test_doc_files_linux}"
              } else {
                  test_doc_files_linux = changedDocFiles
                  if (test_doc_files_linux) {
                    println "test_doc_files_linux = ${test_doc_files_linux}"
                  } else {
                    println "No documentation files changed for linux"
                  }
              }
              def docChangedFilesWindowsMatcher = (commitMsg =~ /\[test_doc_files_windows=([^\]]+)\]/)
              def docChangedFilesWindowsValue = docChangedFilesWindowsMatcher ? docChangedFilesWindowsMatcher[0][1] : null
              docChangedFilesWindowsMatcher = null // Matcher is not serializable; null it before CPS checkpoint
              if (docChangedFilesWindowsValue) {
                  // Validate each entry is a safe .md path (no shell metacharacters)
                  docChangedFilesWindowsValue.split(' ').each { entry ->
                      if (!(entry ==~ /[a-zA-Z0-9_\/.\-]+\.md/)) {
                          error "Invalid test_doc_files_windows entry: '${entry}'. Must be a .md file path with no special characters."
                      }
                        if (!changedDocPaths.contains(entry)) {
                          error "Invalid test_doc_files_windows entry: '${entry}' is not a selected documentation page."
                        }
                  }
                  test_doc_files_windows = docChangedFilesWindowsValue.replaceAll(' ', '\n')
                  println "Commit override: test_doc_files_windows = ${test_doc_files_windows}"
              } else {
                  test_doc_files_windows = changedDocFiles
                  if (test_doc_files_windows) {
                    println "test_doc_files_windows = ${test_doc_files_windows}"
                  } else {
                    println "No documentation files changed for windows"
                  }
              }
                }
              }
            }
          }
        }
        stage('Style, SDL') {
          parallel {
            stage('Style check') {
              agent {
                label "${agent_name_linux}"
              }
              steps {
                script {
                  timeout(time: 20, unit: 'MINUTES') {
                  withGithubStageStatus('jenkins/oncommit/style-check', 'Style check') {
                    sh 'make style'
                  }
                  }
                }
              }
            }
            stage('Sdl check') {
              agent {
                label "${agent_name_linux}"
              }
              steps {
                script {
                  timeout(time: 20, unit: 'MINUTES') {
                  withGithubStageStatus('jenkins/oncommit/sdl-check', 'SDL check') {
                    sh 'make sdl-check'
                  }
                  }
                }
              }
            }
            stage('Pylint functional tests') {
              agent {
                label "${agent_name_linux}"
              }
              when { expression { functional_tests_changed == "true" } }
              steps {
                  sh 'python3 -m venv .venv-pylint && . .venv-pylint/bin/activate && pip install -r tests/requirements.txt && python3 -m pylint --rcfile=tests/functional/pylintrc tests/functional'
              }
            }
          }
        }
        stage('Cleanup node') {
          agent {
            label 'win_ovms'
          }
          steps {
            script {
              timeout(time: 30, unit: 'MINUTES') {
                withGithubStageStatus('jenkins/oncommit/cleanup-node', 'Cleanup node') {
                  agent_name_windows = env.NODE_NAME
                  def windows = load 'ci/loadWin.groovy'
                  if (windows != null) {
                      windows.cleanup_directories()
                  } else {
                      error "Cannot load ci/loadWin.groovy file."
                  }
                }
              }
            }
          }
        }
        stage('Build') {
          parallel {
            stage("Build linux") {
              agent {
                label "${agent_name_linux}"
              }
              when { expression { image_build_needed == "true" } }
              environment {
                OVMS_BAZEL_REMOTE_CACHE_URL = "${env.OVMS_BAZEL_REMOTE_CACHE_URL ?: 'http://mclx-23.sclab.intel.com:8666'}"
              }
              steps {
                  script {
                    timeout(time: 4, unit: 'HOURS') {
                    withGithubStageStatus('jenkins/oncommit/build-linux', 'Build linux') {
                    def runTestsFlag = export_models_changed == "true" ? "1" : "0"
                    sh "echo 'Build linux RUN_TESTS=${runTestsFlag} (export_models_changed=${export_models_changed})'"
                    sh "echo build --remote_cache=${env.OVMS_BAZEL_REMOTE_CACHE_URL} > .user.bazelrc"
                    sh "echo test:linux --test_env https_proxy=${env.HTTPS_PROXY} >> .user.bazelrc"
                    sh "echo test:linux --test_env http_proxy=${env.HTTP_PROXY} >> .user.bazelrc"
                    withCredentials([usernamePassword(credentialsId: 'workflow_lab_mediapipe', usernameVariable: 'GIT_USERNAME', passwordVariable: 'TOKEN')]) {
                      sh "make ovms_builder_image BASE_OS=ubuntu24 RUN_TESTS=${runTestsFlag} OPTIMIZE_BUILDING_TESTS=1 OVMS_CPP_IMAGE_TAG=${shortCommit} BUILD_IMAGE=openvino/model_server-build:${shortCommit}"

                      // release_image
                      sh "make release_image BASE_OS=ubuntu24 RUN_TESTS=0 GPU=1 NPU=1 OVMS_CPP_IMAGE_TAG=${shortCommit} BUILD_IMAGE=openvino/model_server-build:${shortCommit}"
                      sh "make run_lib_files_test OVMS_CPP_IMAGE_TAG=${shortCommit}"
                      if ( test_doc_files_linux ) {
                          sh "docker save openvino/model_server:${shortCommit} | gzip > ovms_release_image.tar.gz"
                          stash name: 'ovms-release-image', includes: 'ovms_release_image.tar.gz'
                          sh "rm -f ovms_release_image.tar.gz"
                      }
                    }
                    }
                    }
                  }
              }
            }
            stage('Build windows') {
              agent {
                label 'win_ovms'
              }
              when { expression { win_image_build_needed == "true" } }
              // Uncomment to build OV from source
              // environment {
              //   OV_USE_BINARY = "0"
              // }
              steps {
                  script {
                  timeout(time: 4, unit: 'HOURS') {
                      withGithubStageStatus('jenkins/oncommit/build-windows', 'Build windows') {
                      agent_name_windows = env.NODE_NAME
                      echo sh(script: 'env|sort', returnStdout: true)
                      if (! env.OVMS_BAZEL_REMOTE_CACHE_URL) {
                        env.OVMS_BAZEL_REMOTE_CACHE_URL = "http://mclx-23.sclab.intel.com:8666"
                      }
                      def windows = load 'ci/loadWin.groovy'
                      if (windows != null) {
                        try {
                          windows.setup_bazel_remote_cache()
                          windows.install_dependencies()
                          windows.clean()
                          windows.build()
                          stash name: 'ovms-windows-package', includes: 'dist\\windows\\ovms.zip'
                        } finally {
                          windows.archive_build_artifacts()
                        }
                      } else {
                          error "Cannot load ci/loadWin.groovy file."
                      }
                        }
                    }
                  }
              }
            }
          }
        }
        stage("Tests in parallel") {
          parallel {
            stage("Run unit tests") {
              agent {
                label "${agent_name_linux}"
              }
              when { expression { image_build_needed == "true" } }
              steps {
              script {
                timeout(time: 120, unit: 'MINUTES') {
                withGithubStageStatus('jenkins/oncommit/unit-tests-linux', 'Linux unit tests') {
                  println "Running unit tests: NODE_NAME = ${env.NODE_NAME}"
                  try {
                      sh "make run_unit_tests BASE_OS=ubuntu24 TEST_LLM_PATH=${HOME}/ovms_models/llm_models_ovms/OVMS_C OVMS_CPP_IMAGE_TAG=${shortCommit}"
                  }
                  finally {
                      archiveArtifacts allowEmptyArchive: true, artifacts: "test_logs.tar.gz"
                      archiveArtifacts allowEmptyArchive: true, artifacts: "linux_tests_summary.log"
                  }
                }
                }
              } 
              }
            }
            stage("Functional tests linux") {
              agent {
                label "${agent_name_linux}"
              }
              when { expression { image_build_needed == "true" || functional_tests_changed == "true" } }
              steps {
                script {
                  timeout(time: 120, unit: 'MINUTES') {
                  withGithubStageStatus('jenkins/oncommit/functional-tests', 'Functional tests') {
                    println "Running on NODE = ${env.NODE_NAME}"
                    def cmd_envs = "TEST_LLM_PATH=${HOME}/ovms_models/llm_models_ovms/OVMS_C TT_XDIST_WORKERS=10 TT_DISABLE_DMESG_LOG_MONITOR=False"
                    def cmd = ""
                    if (image_build_needed == "true") {
                      cmd = "make test_functional TT_OVMS_IMAGE_NAME=openvino/model_server:${shortCommit} TT_OVMS_IMAGE_LOCAL=True ${cmd_envs}"
                    } else {
                      cmd = "make test_functional TT_OVMS_IMAGE_NAME=registry.toolbox.iotg.sclab.intel.com/openvino/model_server:ubuntu24_main ${cmd_envs}"
                    }
                    try {
                      // bash + pipefail keeps the test exit code while tee writes the log
                      sh "#!/bin/bash\nset -o pipefail\n${cmd} 2>&1 | tee functional_tests.log"
                    } finally {
                      archiveArtifacts allowEmptyArchive: true, artifacts: "functional_tests.log,report.xml,report.html"
                    }
                  }
                  }
                }
              }            
            }
            stage("Extended functional tests") {
              agent {
                label "${agent_name_linux}"
              }
              when { expression { image_build_needed == "true" || functional_tests_changed == "true" } }
              steps {
                script {
                  timeout(time: 120, unit: 'MINUTES') {
                  withGithubStageStatus('jenkins/oncommit/extended-functional-tests', 'Extended functional tests') {
                    println "Running on NODE = ${env.NODE_NAME}"
                    dir ('extended_functional_tests') {
                      checkout scmGit(branches: [[name: validation_branch]], userRemoteConfigs: [[credentialsId: 'workflow-lab', url: 'https://github.com/intel-innersource/frameworks.ai.openvino.model-server.tests.git']])
                      sh "pwd"
                      def pwd = sh(returnStdout:true, script: "pwd").strip()
                      def cmd_venv = "make create-venv TT_OVMS_C_REPO_PATH=../"
                      def cmd_links = "rm -f tests/functional && ln -s ${pwd}/../tests/functional tests/functional"
                      def cmd_venv_activate = ". .venv/bin/activate"
                      def cmd_export = "export TT_OVMS_C_REPO_PATH=../ && export TT_ON_COMMIT_TESTS=True && export TT_XDIST_WORKERS=10"
                      def cmd_run_tests = "pytest tests -n 10 --dist loadgroup --ignore=tests/functional"
                      def cmd = ""
                      if (image_build_needed == "true") {
                        cmd = "${cmd_venv} && ${cmd_links} && ${cmd_venv_activate} && ${cmd_export} && export TT_OVMS_IMAGE_NAME=openvino/model_server:${shortCommit} && export TT_OVMS_IMAGE_LOCAL=True && ${cmd_run_tests} --ignore=tests/functional"
                      } else {
                        cmd = "${cmd_venv} && ${cmd_links} && ${cmd_venv_activate} && ${cmd_export} && ${cmd_run_tests}"
                      }
                      try {
                        sh "#!/bin/bash\nset -o pipefail\n${cmd} 2>&1 | tee extended_functional_tests.log"
                      } finally {
                        archiveArtifacts allowEmptyArchive: true, artifacts: "extended_functional_tests.log"
                      }
                    }
                  }
                  }
                }
              }
            }
            stage("Documentation tests linux") {
              agent none
              when {
                expression { test_doc_files_linux && !disable_doc_tests_linux }
                beforeAgent true
              }
              steps {
                node(test_agent_linux) {
                  timeout(time: 180, unit: 'MINUTES') {
                  script {
                    withGithubStageStatus('jenkins/oncommit/doc-tests-linux', 'Linux doc tests') {
                      println "Running on NODE = ${env.NODE_NAME}"
                      checkout scm
                      dir ('documentation_tests') {
                        deleteDir()
                      }
                      def docFiles = test_doc_files_linux.split('\n').collect { "--doc-file '${it}'" }.join(' ')
                      def docDevices = '--doc-device AUTO'
                      sh 'python3 -m venv tests/.venv && tests/.venv/bin/python -m pip install -r tests/requirements.txt'
                      def docImage = 'registry.toolbox.iotg.sclab.intel.com/openvino/model_server:ubuntu24_main'
                      if ( image_build_needed == "true" ) {
                          unstash 'ovms-release-image'
                          sh "gunzip -c ovms_release_image.tar.gz | docker load"
                          sh "rm -f ovms_release_image.tar.gz"
                          docImage = "openvino/model_server:${shortCommit}"
                      }
                      def cmd = "tests/.venv/bin/python -m pytest tests/documentation/test_documentation.py ${docFiles} ${docDevices} --ovms-image '${docImage}' --doc-work-dir documentation_tests --capture=tee-sys --junitxml=documentation_tests_linux.xml --doc-command-timeout 3600"
                      try {
                        sh "#!/bin/bash\nset -o pipefail\n${cmd} 2>&1 | tee documentation_tests_linux.log"
                      } finally {
                        def docLogExcludes = '**/ovms-*.log,**/docker-ovms-doc-*.log'
                        if (findFiles(glob: 'documentation_tests/**/*.log', excludes: docLogExcludes).length > 0) {
                          zip zipFile: 'documentation_tests/documentation_tests_linux_logs.zip', glob: 'documentation_tests/**/*.log', exclude: docLogExcludes, overwrite: true
                        }
                        archiveArtifacts(artifacts: 'documentation_tests/**/*.log,documentation_tests/documentation_tests_linux_logs.zip,documentation_tests_linux.log,documentation_tests_linux.xml', excludes: docLogExcludes, allowEmptyArchive: true)
                        junit testResults: 'documentation_tests_linux.xml', allowEmptyResults: true
                      }
                    }
                  }
                  }
                }
              }
            }
            stage('Test windows') {
              agent {
                label "${agent_name_windows}"
              }
              when { expression { win_image_build_needed == "true" } }
              steps {
                  script {
                    timeout(time: 120, unit: 'MINUTES') {
                    withGithubStageStatus('jenkins/oncommit/unit-tests-windows', 'Windows unit tests') {
                      def windows = load 'ci/loadWin.groovy'
                      println "Running unit tests: NODE_NAME = ${env.NODE_NAME}"
                      echo sh(script: 'env|sort', returnStdout: true)
                      if (windows != null) {
                          try {
                            windows.setup_bazel_remote_cache()
                            windows.install_dependencies()
                            windows.unit_test()
                          } finally {
                            windows.archive_test_artifacts()
                          }
                      } else {
                          error "Cannot load ci/loadWin.groovy file."
                        }
                    }
                    }
                  }
              }
            }
            stage("Functional tests windows") {
              agent {
                label "${agent_name_windows}"
              }
              when { expression { win_image_build_needed == "true" || functional_tests_changed == "true" } }
              steps {
                  script {
                    timeout(time: 120, unit: 'MINUTES') {
                    withGithubStageStatus('jenkins/oncommit/functional-tests-windows', 'Windows functional tests') {
                      def windows = load 'ci/loadWin.groovy'
                      println "Running functional tests: NODE_NAME = ${env.NODE_NAME}"
                      // Null means the package built in this run (restored by unstash)
                      def artifactsPath = null
                      if (win_image_build_needed == "true") {
                          // Parallel stages on one node get separate workspaces, so restore the package built earlier
                          unstash 'ovms-windows-package'
                      } else {
                          artifactsPath = '\\\\10.102.76.118\\data\\cv_bench_cache\\OVMS_do_not_remove\\ovms-windows-with_python-main-latest.zip'
                      }
                      if (windows != null) {
                          try {
                            windows.setup_bazel_remote_cache()
                            windows.install_dependencies()
                            windows.functional_test(artifactsPath)
                          } finally {
                            windows.archive_test_artifacts()
                          }
                      } else {
                          error "Cannot load ci/loadWin.groovy file."
                        }
                    }
                    }
                  }
              }
            }
            stage("Documentation tests windows") {
              agent none
              when {
                expression { test_doc_files_windows && !disable_doc_tests_windows }
                beforeAgent true
              }
              steps {
                node(test_agent_windows) {
                  timeout(time: 180, unit: 'MINUTES') {
                  script {
                    withGithubStageStatus('jenkins/oncommit/doc-tests-windows', 'Windows doc tests') {
                      println "Running on NODE = ${env.NODE_NAME}"
                      checkout scm
                      dir ('documentation_tests') {
                        deleteDir()
                      }
                      def docFiles = test_doc_files_windows.split('\n').collect { "--doc-file \"${it}\"" }.join(' ')
                      def docDevices = '--doc-device AUTO'
                      bat 'python -m venv tests\\.venv && tests\\.venv\\Scripts\\python.exe -m pip install -r tests\\requirements.txt'
                      def docBinary = params.DOC_TEST_OVMS_BINARY?.trim()
                      if (!docBinary) {
                        def packagePath = '\\\\10.102.76.118\\data\\cv_bench_cache\\OVMS_do_not_remove\\ovms-windows-with_python-main-latest.zip'
                        if (win_image_build_needed == "true") {
                            unstash 'ovms-windows-package'
                            packagePath = 'dist\\windows\\ovms.zip'
                        }
                        withEnv(["DOC_PACKAGE_PATH=${packagePath}"]) {
                          // Use tar instead of Expand-Archive: the -DestinationPath parameter
                          // requires Microsoft.PowerShell.Archive (PowerShell 5.0+), which is
                          // not available on all Jenkins Windows agents. tar.exe is built into
                          // Windows 10+/Server 2019+ and supports -f for extraction.
                          bat '''@echo off
if not exist documentation_tests\\package mkdir documentation_tests\\package
tar -xf "%DOC_PACKAGE_PATH%" -C documentation_tests\\package
if errorlevel 1 (
  echo Error: Failed to extract package from %DOC_PACKAGE_PATH%
  exit /b 1
)'''
                        }
                        docBinary = 'documentation_tests\\package'
                      }
                      def cmd = "tests\\.venv\\Scripts\\python.exe -m pytest tests/documentation/test_documentation.py ${docFiles} ${docDevices} --doc-work-dir documentation_tests/work --capture=tee-sys --junitxml=documentation_tests_windows.xml"
                      withEnv(["OVMS_BINARY=${docBinary}"]) {
                        try {
                          // cmd.exe has no pipefail: redirect to the log, keep the exit code, then print the log
                          def exitCode = bat(returnStatus: true, script: "${cmd} > documentation_tests_windows.log 2>&1\nset \"rc=%errorlevel%\"\n@if exist documentation_tests_windows.log type documentation_tests_windows.log\n@exit /b %rc%")
                          if (exitCode != 0) {
                              error "Documentation tests windows command failed with exit code ${exitCode}"
                          }
                        } finally {
                          def docLogExcludes = '**/ovms-*.log,**/docker-ovms-doc-*.log'
                          if (findFiles(glob: 'documentation_tests/work/**/*.log', excludes: docLogExcludes).length > 0) {
                            zip zipFile: 'documentation_tests/documentation_tests_windows_logs.zip', glob: 'documentation_tests/work/**/*.log', exclude: docLogExcludes, overwrite: true
                          }
                          archiveArtifacts(artifacts: 'documentation_tests/work/**/*.log,documentation_tests/documentation_tests_windows_logs.zip,documentation_tests_windows.log,documentation_tests_windows.xml', excludes: docLogExcludes, allowEmptyArchive: true)
                          junit testResults: 'documentation_tests_windows.xml', allowEmptyResults: true
                        }
                      }
                    }
                  }
                  }
                }
              }
            }
          }
        }
    }
}
