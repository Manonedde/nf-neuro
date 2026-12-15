// ** Local module of the LESION_SEGMENTATION subworkflow.                                ** //
// ** STAPLE fusion (Simultaneous Truth And Performance Level Estimation, Warfield et al.,  ** //
// ** IEEE TMI 2004) of binary segmentations with ANTs ImageMath.                          ** //
// ** Same interface as IMAGE_ANTSMATH: to be replaced by it once ImageMath STAPLE is      ** //
// ** supported by the image/antsmath module of nf-neuro.                                  ** //
//
// input:  [ meta, binary masks (2 or more, same grid) ]
// output: [ meta, probability map (float32, [0, 1]) of the estimated true segmentation ]
//
// ext:
//   confidence_weighting  float in ]0, 1], prior weight given to the raters (default: 0.5).
//                         0 gives an undefined (NaN) output and is refused.
//   suffix                suffix of the output file name (default: "staple").
//   single_thread         run ImageMath on a single thread (default: false).
process IMAGE_STAPLE {
    tag "$meta.id"
    label 'process_single'

    container "scilus/scilus:2.2.2"

    input:
        tuple val(meta), path(masks, arity: '2..*')

    output:
        tuple val(meta), path("*.nii.gz"), emit: image
        path "versions.yml",               emit: versions

    when:
        task.ext.when == null || task.ext.when

    script:
    def prefix = task.ext.prefix ?: "${meta.id}"
    def suffix = task.ext.suffix ?: "staple"
    def confidence_weighting = task.ext.confidence_weighting != null ? task.ext.confidence_weighting as Float : 0.5
    assert confidence_weighting > 0 && confidence_weighting <= 1 :
        "IMAGE_STAPLE: confidence_weighting must be in ]0, 1], got ${confidence_weighting}."

    """
    export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=${task.ext.single_thread ? 1 : task.cpus}
    export OMP_NUM_THREADS=${task.ext.single_thread ? 1 : task.cpus}

    # ImageMath writes one probability map per label, suffixed by the label (0001 for label 1).
    ImageMath 3 staple_.nii.gz STAPLE $confidence_weighting $masks

    if [[ ! -f staple_0001.nii.gz ]]; then
        echo "Error: STAPLE output for label 1 is missing (are the inputs binary masks?)." >&2
        exit 1
    fi
    mv staple_0001.nii.gz ${prefix}_${suffix}.nii.gz
    rm -f staple_*.nii.gz

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        ants: \$(antsRegistration --version | grep "Version" | sed -E 's/.*: v?([0-9.a-zA-Z-]+).*/\\1/')
    END_VERSIONS
    """

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    def suffix = task.ext.suffix ?: "staple"

    """
    set +e
    function handle_code () {
    local code=\$?
    ignore=( 1 )
    [[ " \${ignore[@]} " =~ " \$code " ]] || exit \$code
    }
    trap 'handle_code' ERR
    ImageMath

    touch ${prefix}_${suffix}.nii.gz

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        ants: \$(antsRegistration --version | grep "Version" | sed -E 's/.*: v?([0-9.a-zA-Z-]+).*/\\1/')
    END_VERSIONS
    """
}
