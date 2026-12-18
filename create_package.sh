#!/bin/bash
# Copyright (c) 2023 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# This script should be used inside the build image to create a binary package based on the compiled artifacts
set -e
# Set default value for variables
: "${FUZZER_BUILD:=0}"
env
mkdir -vp /ovms_release/bin
mkdir -vp /ovms_release/lib

# Do not link this tokenizer lib as it has old protobuf sentencepiece symbols the conflict with new protobuf from ovsm
if [ "$ov_use_binary" == "0" ] ; then cp -v /openvino_tokenizers/build/src/libopenvino_tokenizers.so /ovms_release/lib/ ; fi

# Dereference Bazel output symlinks so release artifacts do not point to the
# build container's Bazel cache.
# Narrow python filter to versioned interpreter SONAMEs only, so libovmspython.so and libpython_calculators.so are still copied.
find /ovms/bazel-out/k8-*/bin -iname '*.so*' ! -type d \
    ! -name "libgtest.so" ! -name "*gtest*" ! -name "*googletest*" \
	! -name "libno_opencv_audit.so" \
    ! -name "*params" ! -name "*.hana.*" ! -name "*runfiles_manifest*" \
    ! -name "py_generate_pipeline.cpython*" ! -name "lib_node_*" \
    ! -name "libazure-*" ! -name "pyovms.so" ! -name "*.repo_mapping" \
	! -name "libexternal_Sjsoncpp_Slibjsoncpp.so" \
    ! -path "*/_solib_k8/*" ! -path "*test_python_binding*" \
    ! -name "libpython[0-9]*.so*" \
	-exec cp -vLf --remove-destination {} /ovms_release/lib/ \;

# Copy pyovms.so directly as a file (not symlink) to avoid broken Bazel cache paths.
if [ "$FUZZER_BUILD" == "0" ]; then
    find /ovms/bazel-out/k8-*/bin/src/python/binding -name 'pyovms.so' -type f -exec cp -v {} /ovms_release/lib/ \;
fi

# Copy Azure SDK libs directly from the CMake install prefix so that the
# unversioned .so files are local relative symlinks (not absolute Bazel cache paths).
find /azure-sdk-install/lib -maxdepth 1 -name 'libazure-*.so*' -exec cp -vP {} /ovms_release/lib/ \;

# Defensive cleanup: keep Bazel runfiles metadata out of release payloads.
rm -f /ovms_release/lib/*.runfiles_manifest
if find -L /ovms_release/lib -type l -print -quit | grep -q .; then
	echo "Release staging contains broken symbolic links."
	find -L /ovms_release/lib -type l -printf '%p -> %l\n'
	exit 1
fi

# Bundle espeak-ng data files when espeak was enabled in the Bazel build.
# rules_foreign_cc places the cmake install tree under copy_<rule>/espeak-ng/
# inside bazel-out. Both the shared library (picked up by the find above)
# and the espeak-ng-data directory are required at runtime.
ESPEAK_DATA_SRC=$(find /ovms/bazel-out/k8-*/bin/external/espeak_ng -type f -path '*/espeak-ng-data/phontab' -printf '%h\n' 2>/dev/null | head -n 1 || true)
if [ -n "$ESPEAK_DATA_SRC" ] && [ -d "$ESPEAK_DATA_SRC" ] ; then
    mkdir -p /ovms_release/share
    cp -rL "$ESPEAK_DATA_SRC" /ovms_release/share/ ;
    chmod -R u+w /ovms_release/share/espeak-ng-data 2>/dev/null || true ;
fi
# Resolve the packaged eSpeak shared object dynamically so version bumps
# do not require touching this script.
ESPEAK_REAL=$(find /ovms_release/lib -maxdepth 1 -type f -name 'libespeak-ng.so.*' -printf '%f\n' | sort -V | tail -n 1 || true)
if [ -n "$ESPEAK_REAL" ]; then
    cd /ovms_release/lib
    rm -f libespeak-ng.so
    # If the only real file is the SONAME itself (libespeak-ng.so.1), keep it as-is.
    if [ "$ESPEAK_REAL" != "libespeak-ng.so.1" ]; then
        rm -f libespeak-ng.so.1
        ln -s "$ESPEAK_REAL" libespeak-ng.so.1
    fi
    ln -s libespeak-ng.so.1 libespeak-ng.so
    cd - >/dev/null
fi
cd /ovms_release/lib/ ; rm -f libcurl.so*

# Remove GPU plugin for CPU images?
# Remove OpenCL for CPU images?

rm -rf \
	/ovms_release/lib/libssl.so \
	/ovms_release/lib/libexternal_Szlib_Slibzlib.so \
	/ovms_release/lib/py_openvino_genai.cpython-*-x86_64-linux-gnu.so \
	/ovms_release/lib/libinference_calculator_cc_proto.so \
	/ovms_release/lib/libzlib.so \
	/ovms_release/lib/libface_detection_cc_proto.so \
	/ovms_release/lib/_crypt.cpython-*-x86_64-linux-gnu.so \
	/ovms_release/lib/_testclinic.cpython-*-x86_64-linux-gnu.so \
	/ovms_release/lib/libface_detection_options_registry.so \
	/ovms_release/lib/libinference_calculator_options_registry.so


# Remove coverage libraries
if [ -f /ovms_release/lib/libjava.so ] ; then cd /ovms_release/lib/ && \
    rm -rf  libatk-wrapper.so libattach.so libawt_headless.so libawt.so libawt_xawt.so libdt_socket.so libfreetype.so \
	libextnet.so libfontmanager.so libinstrument.so libj2gss.so libj2pcsc.so libj2pkcs11.so libjaas.so \
	libjavajpeg.so libjava.so libjawt.so libjdwp.so libjimage.so libjli.so libjsig.so libjsound.so libjvm.so \
	liblcms.so libmanagement_agent.so libmanagement_ext.so libmanagement.so libmlib_image.so libnet.so libnio.so \
	libprefs.so librmi.so libsaproc.so libsctp.so libsplashscreen.so libsunec.so libsystemconf.so libunpack.so libverify.so libzip.so ; \
fi

# Remove capi temp libraries
if [ -f /ovms_release/lib/libsrc_Slibovms_Ushared.so ] ; then \
    rm -rf  /ovms_release/lib/libsrc_Slibovms_Ushared.so \
	/ovms_release/lib/libprediction_service_proto.so-2.params \
	/ovms_release/lib/libovms_shared.so-2.params ; \
fi

# Add Python bindings for pyovms, openvino, openvino_tokenizers and openvino_genai, so they are all available for OVMS Python servables
# Keep explicit copies for Python runtime/plugin artifacts so release staging
# remains stable even if the generic *.so copy filter changes.
if [ "$FUZZER_BUILD" == "0" ]; then
	OVMS_PY_RUNTIME_LIB=$(find /ovms/bazel-out/k8-*/bin -type f -name 'libovmspython.so' | head -n 1 || true)
	OVMS_PY_CALCULATORS_LIB=$(find /ovms/bazel-out/k8-*/bin -type f -name 'libpython_calculators.so' | head -n 1 || true)
	if [ -z "$OVMS_PY_RUNTIME_LIB" ] || [ -z "$OVMS_PY_CALCULATORS_LIB" ]; then
		echo "Missing Python runtime/plugin shared libraries in bazel outputs. Ensure //src/python:libovmspython and //src/python:libpython_calculators are built."
		exit 1
	fi
# --remove-destination overwrites any prior symlink staged by the generic *.so find above.
	cp -vLf --remove-destination "$OVMS_PY_RUNTIME_LIB" /ovms_release/lib/
	cp -vLf --remove-destination "$OVMS_PY_CALCULATORS_LIB" /ovms_release/lib/
# Verify the copies landed in the staging directory.
	if [ ! -f /ovms_release/lib/libovmspython.so ] || [ ! -f /ovms_release/lib/libpython_calculators.so ]; then
		echo "Missing libovmspython.so or libpython_calculators.so in package staging after cp."
		exit 1
	fi
fi

cp -r /opt/intel/openvino/python /ovms_release/lib/python
if [ "$FUZZER_BUILD" == "0" ]; then mv /ovms_release/lib/pyovms.so /ovms_release/lib/python ; fi
mv /ovms_release/lib/python/bin/convert_tokenizer /ovms_release/bin/convert_tokenizer
chmod +x /ovms_release/bin/convert_tokenizer
mkdir -p /ovms_release/lib/python/openvino_genai-2027.0.0.dist-info
echo $'Metadata-Version: 1.0\nName: openvino-genai\nVersion: 2027.0.0\nRequires-Python: >=3.9\nRequires-Dist: openvino-genai~=2027.0.0' > /ovms_release/lib/python/openvino_genai-2027.0.0.dist-info/METADATA

if [ -f /opt/intel/openvino/runtime/lib/intel64/plugins.xml ]; then cp /opt/intel/openvino/runtime/lib/intel64/plugins.xml /ovms_release/lib/ ; fi
find /opt/intel/openvino/runtime/lib/intel64/ -iname '*.mvcmd*' -exec cp -vP {} /ovms_release/lib/ \;
if [ -d /opt/intel/openvino/runtime/3rdparty ] ; then find /opt/intel/openvino/runtime/3rdparty/ -iname '*libtbb.so*' -exec cp -vP {} /ovms_release/lib/ \;; fi
if [[ $debug_bazel_flags == *"--copt=-g -c dbg"* ]]; then find /opt/intel/openvino/runtime/3rdparty/ -iname '*libtbb_debug*' -exec cp -vP {} /ovms_release/lib/ \;; fi
find /opt/opencv/lib/ -iname '*.so*' -exec cp -vP {} /ovms_release/lib/ \;
cp /opt/opencv/share/licenses/opencv4/* /ovms/release_files/thirdparty-licenses/

# Bundle eSpeak-ng license text when eSpeak artifacts are included.
# The source repository is checked out under Bazel external trees.
ESPEAK_LICENSE_SRC=$(find /ovms/bazel-out/k8-*/bin/external/espeak_ng -type f \
	\( -name 'COPYING*' -o -name 'LICENSE*' \) \
	2>/dev/null | head -n 1 || true)
if [ -n "$ESPEAK_LICENSE_SRC" ] && [ -f "$ESPEAK_LICENSE_SRC" ] ; then
	cp -v "$ESPEAK_LICENSE_SRC" /ovms/release_files/thirdparty-licenses/espeak-ng.LICENSE.txt
fi

if [[ "$BASE_OS" == redhat* ]] ; then cp -P /usr/lib64/libOpenCL.so* /ovms_release/lib/ ; fi
if [[ "$BASE_OS" =~ "ubuntu" ]] ; then cp -P /usr/lib/x86_64-linux-gnu/libOpenCL.so* /ovms_release/lib/ ; fi

# libxml2 is a runtime dependency of the ovms binary (Dockerfile.ubuntu apt-installs
# it into the runtime image), but it is provided by the base image rather than by
# bazel-out, so the portable tarball never bundled it. The Docker image is therefore
# fine while the baremetal package fails to start on any host whose system libxml2 /
# ICU soname differs from the ubuntu build base -- e.g. Ubuntu 26.04 ships
# libxml2.so.16 + ICU 78, not the libxml2.so.2 + ICU 74 this build links against:
#   ovms: error while loading shared libraries: libxml2.so.2: cannot open shared object file
# Bundle libxml2 and its ICU dependency chain (ovms -> libxml2.so.2 -> libicuuc ->
# libicudata) so the tarball is self-contained. The copies land before the patchelf
# rpath pass below, so they get '$ORIGIN/../lib' and resolve one another in the bundle.
# See https://github.com/openvinotoolkit/model_server/issues/4362
if [[ "$BASE_OS" =~ "ubuntu" ]] ; then
	cp -P /usr/lib/x86_64-linux-gnu/libxml2.so.2* /ovms_release/lib/
	cp -P /usr/lib/x86_64-linux-gnu/libicuuc.so.* /ovms_release/lib/
	cp -P /usr/lib/x86_64-linux-gnu/libicudata.so.* /ovms_release/lib/
fi

if [ "$FUZZER_BUILD" == "0" ]; then find /ovms/bazel-bin/src -name 'ovms' -type f -exec cp -v {} /ovms_release/bin \; ; fi;
cd /ovms_release/bin
if [ "$FUZZER_BUILD" == "0" ]; then
	if ! command -v readelf >/dev/null 2>&1; then
		echo "Cannot verify OVMS Python linkage: readelf is unavailable."
		exit 1
	fi
	ovms_needed=$(readelf -d ./ovms)
	if echo "$ovms_needed" | grep -Eiq '[(]NEEDED[)].*(libpython[0-9.]*[.]so|libovmspython[.]so)'; then
		echo "OVMS binary must not link directly against libpython."
		exit 1
	fi
	if echo "$ovms_needed" | grep -Eiq '[(]NEEDED[)].*opencv'; then
		echo "OVMS binary must not link directly against OpenCV; use optional runtime plugins."
		exit 1
	fi
	if [ ! -f ../lib/libovms_opencv_image_decoder.so ]; then
		echo "Missing optional OpenCV image decoder plugin in package staging."
		exit 1
	fi
	if [[ "$debug_bazel_flags" != *"mp_off"* && "$debug_bazel_flags" != *"disable_mediapipe"* ]]; then
		if ! command -v nm >/dev/null 2>&1; then
			echo "Cannot verify OVMS MediaPipe symbols: nm is unavailable."
			exit 1
		fi
		runtime_library=../lib/libovms_mediapipe_runtime_shared.so
		if [ ! -f "$runtime_library" ]; then
			echo "Missing MediaPipe runtime shared library: $runtime_library."
			exit 1
		fi
		exported_symbols=$(nm -D "$runtime_library" | awk '$2 ~ /^[A-TV-Z]$/ { print $3 }')
		for symbol in \
			OVMS_MPFactoryCreate \
			OVMS_MPFactoryDestroy \
			OVMS_MPFactoryGetLastError \
			OVMS_MPFactoryProcessConfig \
			OVMS_MPFactoryCreateExecutor \
			OVMS_MPFactoryCreateExecutorHandle \
			OVMS_MPFactoryDefinitionExists \
			OVMS_MPFactoryWakeUpDefinition \
			OVMS_MPFactoryPutToSleepDefinition \
			OVMS_MPFactoryRetireDefinition \
			OVMS_MPFactoryIsDefinitionRetired \
			OVMS_MPFactoryIsDefinitionAvailable \
			OVMS_MPFactoryShouldUnloadDefinitionDueToIdle \
			OVMS_MPFactoryHasActiveInference \
			OVMS_MPFactoryGetDefinitionGroupName \
			OVMS_MPFactoryAliasesConflictExcluding \
			OVMS_MPFactoryGetNames \
			OVMS_MPFactoryFindServableDefinitionByName \
			OVMS_MPGraphExportCreateServableConfig \
			OVMS_MPGraphExportCreateServableConfigInMemory; do
			count=$(grep -cx "$symbol" <<< "$exported_symbols" || true)
			if [ "$count" -ne 1 ]; then
				echo "Expected exactly one exported $symbol in OVMS; found $count."
				exit 1
			fi
		done

		registration_artifacts=(./ovms ../lib/libovms_mediapipe_runtime_shared.so ../lib/libovms_llm_calculators.so ../lib/libovms_opencv_calculators.so ../lib/libovmspython.so ../lib/libpython_calculators.so)
		registration_symbol_sets=()
		for artifact in "${registration_artifacts[@]}"; do
			if [ ! -f "$artifact" ]; then
				echo "Missing MediaPipe runtime artifact for registration-symbol check: $artifact."
				exit 1
			fi
			defined_symbols=$(nm -an --defined-only -C "$artifact") || {
				echo "Failed to read symbols from $artifact."
				exit 1
			}
			calculator_options=$(printf '%s\n' "$defined_symbols" \
				| grep -oE '\b[A-Za-z_][A-Za-z0-9_]*CalculatorOptions::ext$' \
				| sed 's/::ext$//' \
				| sort -u)
			registration_symbol_sets+=("$calculator_options")
		done

		registration_symbols_failed=0
		for ((left_index = 0; left_index < ${#registration_artifacts[@]}; ++left_index)); do
			for ((right_index = left_index + 1; right_index < ${#registration_artifacts[@]}; ++right_index)); do
				overlap=$(comm -12 \
					<(printf '%s\n' "${registration_symbol_sets[$left_index]}" | sed '/^$/d' | sort -u) \
					<(printf '%s\n' "${registration_symbol_sets[$right_index]}" | sed '/^$/d' | sort -u))
				if [ -n "$overlap" ]; then
					while IFS= read -r symbol; do
						[ -n "$symbol" ] || continue
						echo "ERROR: duplicate CalculatorOptions symbol $symbol in ${registration_artifacts[$left_index]} and ${registration_artifacts[$right_index]}." >&2
					done <<< "$overlap"
					registration_symbols_failed=1
				fi
			done
		done
		if [ "$registration_symbols_failed" -ne 0 ]; then
			exit 1
		fi
	fi
    patchelf --remove-rpath ./ovms && \
    patchelf --set-rpath '$ORIGIN/../lib/' ./ovms
fi
find /opt/intel/openvino/runtime/lib/intel64/ -iname '*.so*' -exec cp -vP {} /ovms_release/lib/ \;
if [ -e /ovms_release/lib/libopenvino_genai_c.so ]; then rm -rf /ovms_release/lib/libopenvino_genai_c.so* ; fi

# RUNPATH is not inherited by indirect dependencies. Patch every library after
# the final copy, including Python extensions nested below lib/python.
find /ovms_release/lib/ -type f -iname '*.so*' ! -name '*.repo_mapping' -exec bash -e -c '
    for library_path in "$@"; do
        library_dir=$(dirname "$library_path")
        relative_lib_dir=$(realpath --relative-to="$library_dir" /ovms_release/lib)
        library_rpath="\$ORIGIN"
        if [ "$relative_lib_dir" != "." ]; then
            library_rpath="$library_rpath:\$ORIGIN/$relative_lib_dir"
        fi
        patchelf --debug --set-rpath "$library_rpath" "$library_path"
    done
' _ {} +

cd /ovms
cp -v /ovms/release_files/LICENSE /ovms_release/
cp -v /ovms/release_files/metadata.json /ovms_release/
cp -rv /ovms/release_files/thirdparty-licenses /ovms_release/
if [ "$ov_use_binary" == "1" ] ; then cp -rf /opt/intel/openvino/docs/licensing/EULA.txt /ovms/release_files/thirdparty-licenses/openvino.LICENSE.txt; fi
if [ "$ov_use_binary" == "0" ] ; then cp -rf /openvino/LICENSE /ovms/release_files/thirdparty-licenses/openvino.LICENSE.txt; fi
mkdir -vp /ovms_release/include && cp /ovms/src/ovms.h /ovms_release/include
# -A not -a: uutils ls (Ubuntu 26.04) fails recursing into ".."
ls -lAhR /ovms_release/

# removing 29MB of cpython packages for unsupported python versions
rls_python=cpython-"$(python3 --version 2>&1 | awk '{gsub(/\./, "", $2); print $2}' | cut -c1-3)"
find /ovms_release/lib/python/openvino -name *cpython* | grep -vZ $rls_python | xargs rm -rf --

mkdir -p /ovms_pkg/${BASE_OS}
cd /ovms_pkg/${BASE_OS}
tar cf ovms.tar --transform 's/ovms_release/ovms/' /ovms_release/
cd /ovms_release
ls -l
