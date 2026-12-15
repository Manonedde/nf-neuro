include { REGISTRATION_ANTS as REGISTER_FLAIR_TO_T1                } from '../../../modules/nf-neuro/registration/ants/main'
include { REGISTRATION_ANTS as REGISTER_SWI_TO_T1                  } from '../../../modules/nf-neuro/registration/ants/main'
include { REGISTRATION_ANTSAPPLYTRANSFORMS as TRANSFORM_MASK_TO_T1 } from '../../../modules/nf-neuro/registration/antsapplytransforms/main'
include { REGISTRATION_ANTSAPPLYTRANSFORMS as TRANSFORM_PROB_TO_T1 } from '../../../modules/nf-neuro/registration/antsapplytransforms/main'
include { REGISTRATION_ANTSAPPLYTRANSFORMS as TRANSFORM_SHIVAI_TO_T1 } from '../../../modules/nf-neuro/registration/antsapplytransforms/main'
include { SEGMENTATION_LSTAI                                       } from '../../../modules/nf-neuro/segmentation/lstai/main'
include { SEGMENTATION_SAMSEG                                      } from '../../../modules/nf-neuro/segmentation/samseg/main'
include { SEGMENTATION_SHIVAI                                      } from '../../../modules/nf-neuro/segmentation/shivai/main'
include { SEGMENTATION_WMHSYNTHSEG                                 } from '../../../modules/nf-neuro/segmentation/wmhsynthseg/main'
include { IMAGE_MATH as BINARIZE_SHIVAI                            } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as SUM_LESION_VOTES                           } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as MASK_LESION_VOTES                          } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as THRESHOLD_LESION_VOTES                     } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as MEAN_LESION_PROBS                          } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as MASK_LESION_PROBS                          } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as THRESHOLD_LESION_PROBS                     } from '../../../modules/nf-neuro/image/math/main'
include { UTILS_OPTIONS                                            } from '../utils_options/main'
// ** Local module, to be replaced by IMAGE_ANTSMATH once it supports ImageMath STAPLE ** //
include { IMAGE_STAPLE as STAPLE_LESION_MASKS                      } from './local/image_staple/main'
include { IMAGE_MATH as MASK_LESION_STAPLE                         } from '../../../modules/nf-neuro/image/math/main'
include { IMAGE_MATH as THRESHOLD_LESION_STAPLE                    } from '../../../modules/nf-neuro/image/math/main'


workflow LESION_SEGMENTATION {

    // ** Combine white matter lesion segmentation (4 tools).                             ** //
    // **   1. Rigid registration of the FLAIR onto the T1w (REGISTER_FLAIR_TO_T1).       ** //
    // **   2. Lesion segmentation with every enabled tool, each on its native inputs:    ** //
    // **        - LST-AI (T1w + FLAIR, FLAIR space),                                     ** //
    // **        - SAMSEG (T1w + FLAIR in T1w space)                                      ** //
    // **        - SHiVAi (T1w + FLAIR w or w/o SWI, FLAIR space),                        ** //
    // **        - WMH-SynthSeg (FLAIR, in FLAIR space)                                   ** //
    // **   3. Binary masks (nearest neighbour) and probability maps (linear) are         ** //
    // **      brought into T1w space.                                                    ** //
    // **   4. Binary fusion: the masks are summed (vote map, 0..N tools) and thresholded ** //
    // **      on the number of votes required by the fusion strategy.                    ** //
    // **   5. Probabilistic fusion: the probability maps are averaged and thresholded.   ** //
    // **   5b. STAPLE fusion of the binary masks: the performance of each tool is        ** //
    // **      estimated per subject, the STAPLE probability map is thresholded.         ** //
    // **      SHiVAi has no probability map and only takes part in the binary fusion.    ** //
    // **   6. SHiVAi perivascular spaces and lacunes, and microbleeds when an SWI is     ** //
    // **      given, are brought into T1w space with their labels. They are not fused.  ** //
    // **   Both fused maps are restricted to the brain mask and to the tissue (WM + GM)  ** //
    // **   mask, when given.                                                             ** //
    take:
        ch_t1           // channel: [ val(meta), t1 ]
        ch_flair        // channel: [ val(meta), flair ]
        ch_swi          // channel: [ val(meta), swi ], optional (SHiVAi cerebral microbleeds)
        ch_brain_mask   // channel: [ val(meta), brain_mask ], optional (T1w grid)
        ch_tissue_mask  // channel: [ val(meta), tissue_mask ], optional (WM + GM, T1w grid)
        ch_fs_license   // channel: [ fs_license ], required if run_samseg is true
        options         // map: options of the subworkflow, see meta.yml

    main:
        // Merge options with defaults from meta.yml
        UTILS_OPTIONS("${moduleDir}/meta.yml", options, true)
        options = UTILS_OPTIONS.out.options.value

        def fusion_strategies = ['union', 'intersection', 'majority', 'min_votes']
        if ( !(options.fusion_strategy in fusion_strategies) ) {
            error "LESION_SEGMENTATION: invalid fusion_strategy '${options.fusion_strategy}', " +
                "must be one of ${fusion_strategies}."
        }
        // min_tools defaults to 2 (fusions are only meaningful with two tools or more). It can be lowered
        // to 1 to run a single tool: its mask and probability map then pass through the fusions unchanged.
        def n_enabled = [ options.run_lstai, options.run_samseg, options.run_shivai, options.run_wmhsynthseg ]
            .count{ enabled -> enabled }
        def min_tools = Math.max((options.min_tools ?: 2) as Integer, 1)
        if ( n_enabled < min_tools ) {
            error "LESION_SEGMENTATION: ${n_enabled} tool(s) enabled, but min_tools is ${min_tools}. " +
                "Enable more tools among run_lstai, run_samseg, run_shivai and run_wmhsynthseg, or lower min_tools."
        }
        def fusion_strategy = options.fusion_strategy
        def fusion_min_votes = options.fusion_min_votes as Integer
        def prob_threshold = options.prob_threshold as Float
        def staple_threshold = options.staple_threshold as Float

        ch_versions = channel.empty()

        // ** Binary lesion masks: [ meta, tool, mask ] ** //
        ch_t1_space_masks = channel.empty()     // SAMSEG, already in T1w space
        ch_flair_space_masks = channel.empty()  // LST-AI, SHiVAi, WMH-SynthSeg
        // ** Lesion probability maps: [ meta, tool, probseg ] ** //
        ch_t1_space_probs = channel.empty()     // SAMSEG, already in T1w space
        ch_flair_space_probs = channel.empty()  // LST-AI, WMH-SynthSeg, no SHiVAi probability map

        // ** Register the FLAIR onto the T1w (rigid) ** //
        // Use for SAMSEG and SHiVAi, and for warped the FLAIR space maps to T1w space.
        // REGISTRATION_ANTS input: [ meta, fixed, moving, fixed_mask, moving_mask ] *just reminder for me right now sould be skip after
        REGISTER_FLAIR_TO_T1(
            ch_t1
                .join(ch_flair)
                .join(ch_brain_mask, remainder: true)
                .filter{ item -> item[1] && item[2] }  // drop brain masks without T1w + FLAIR
                .map{ meta, t1, flair, brain_mask -> [ meta, t1, flair, brain_mask ?: [], [] ] }
        )
        ch_versions = ch_versions.mix(REGISTER_FLAIR_TO_T1.out.versions.first())

        // ** Register the SWI onto the T1w (rigid), for the subjects that have one - SHiVAi CMB ** //
        REGISTER_SWI_TO_T1(
            ch_t1
                .join(ch_swi)
                .join(ch_brain_mask, remainder: true)
                .filter{ item -> item[1] && item[2] }  // drop brain masks without T1w + SWI
                .map{ meta, t1, swi, brain_mask -> [ meta, t1, swi, brain_mask ?: [], [] ] }
        )
        ch_versions = ch_versions.mix(REGISTER_SWI_TO_T1.out.versions.first())

        // ** LST-AI: T1w + FLAIR, outputs in FLAIR space ** //
        if ( options.run_lstai ) {
            SEGMENTATION_LSTAI( ch_t1.join(ch_flair) )
            ch_versions = ch_versions.mix(SEGMENTATION_LSTAI.out.versions.first())

            ch_flair_space_masks = ch_flair_space_masks.mix(
                SEGMENTATION_LSTAI.out.lesion_mask.map{ meta, mask -> [ meta, 'lstai', mask ] }
            )
            ch_flair_space_probs = ch_flair_space_probs.mix(
                SEGMENTATION_LSTAI.out.lesion_probseg.map{ meta, prob -> [ meta, 'lstai', prob ] }
            )
        }

        // ** SAMSEG: T1w + FLAIR co-registered to the T1w, outputs in T1w space ** //
        ch_samseg_dseg = channel.empty()
        if ( options.run_samseg ) {
            SEGMENTATION_SAMSEG(
                ch_t1
                    .join(REGISTER_FLAIR_TO_T1.out.image_warped)
                    .combine(ch_fs_license)
            )
            ch_versions = ch_versions.mix(SEGMENTATION_SAMSEG.out.versions.first())

            ch_t1_space_masks = ch_t1_space_masks.mix(
                SEGMENTATION_SAMSEG.out.lesion_mask.map{ meta, mask -> [ meta, 'samseg', mask ] }
            )
            ch_t1_space_probs = ch_t1_space_probs.mix(
                SEGMENTATION_SAMSEG.out.lesion_probseg.map{ meta, prob -> [ meta, 'samseg', prob ] }
            )
            ch_samseg_dseg = SEGMENTATION_SAMSEG.out.samseg_dseg
        }

        // ** SHiVAi: T1w + FLAIR (+ SWI when available), WMH labelled map in FLAIR space ** //
        ch_shivai_markers = channel.empty()
        if ( options.run_shivai ) {
            SEGMENTATION_SHIVAI(
                ch_t1
                    .join(ch_flair)
                    .join(ch_swi, remainder: true)
                    .filter{ item -> item[1] && item[2] }  // drop SWI without T1w + FLAIR
                    .map{ meta, t1, flair, swi -> [ meta, t1, flair, swi ?: [] ] }
            )
            ch_versions = ch_versions.mix(SEGMENTATION_SHIVAI.out.versions.first())

            // The WMH map holds one label per lesion cluster: binarize it.
            BINARIZE_SHIVAI(
                SEGMENTATION_SHIVAI.out.wmh_dseg.map{ meta, dseg -> [ meta, dseg, 1 ] }
            )
            ch_versions = ch_versions.mix(BINARIZE_SHIVAI.out.versions.first())

            ch_flair_space_masks = ch_flair_space_masks.mix(
                BINARIZE_SHIVAI.out.image.map{ meta, mask -> [ meta, 'shivai', mask ] }
            )

            // Other small vessel disease markers: perivascular spaces and lacunes (T1w + FLAIR),
            // cerebral microbleeds (SWI only): not fused, output for analysis and QC.
            // [ meta, marker, dseg ] *just reminder for me right now sould be skip after
            ch_shivai_markers = SEGMENTATION_SHIVAI.out.pvs_dseg.map{ meta, dseg -> [ meta, 'pvs', dseg ] }
                .mix(SEGMENTATION_SHIVAI.out.lac_dseg.map{ meta, dseg -> [ meta, 'lac', dseg ] })
                .mix(SEGMENTATION_SHIVAI.out.cmb_dseg.map{ meta, dseg -> [ meta, 'cmb', dseg ] })
        }

        // ** WMH-SynthSeg: FLAIR, outputs in FLAIR space ** //
        if ( options.run_wmhsynthseg ) {
            SEGMENTATION_WMHSYNTHSEG( ch_flair )
            ch_versions = ch_versions.mix(SEGMENTATION_WMHSYNTHSEG.out.versions.first())

            ch_flair_space_masks = ch_flair_space_masks.mix(
                SEGMENTATION_WMHSYNTHSEG.out.lesion_mask.map{ meta, mask -> [ meta, 'wmhsynthseg', mask ] }
            )
            ch_flair_space_probs = ch_flair_space_probs.mix(
                SEGMENTATION_WMHSYNTHSEG.out.lesion_probseg.map{ meta, prob -> [ meta, 'wmhsynthseg', prob ] }
            )
        }

        // ** Bring the FLAIR space maps into T1w space ** //
        // One task per (subject, tool): the tool is carried in the meta so that
        // outputs are identified without relying on file names.
        // ANTSAPPLYTRANSFORMS input: [ meta, images, reference, transformations ] *just reminder for me right now must be skip after
        ch_t1_transform = ch_t1.join(REGISTER_FLAIR_TO_T1.out.forward_image_transform)

        TRANSFORM_MASK_TO_T1(
            ch_flair_space_masks
                .combine(ch_t1_transform, by: 0)
                .map{ meta, tool, mask, t1, transforms -> [ meta + [ lesion_tool: tool ], mask, t1, transforms ] }
        )
        ch_versions = ch_versions.mix(TRANSFORM_MASK_TO_T1.out.versions.first())

        TRANSFORM_PROB_TO_T1(
            ch_flair_space_probs
                .combine(ch_t1_transform, by: 0)
                .map{ meta, tool, prob, t1, transforms -> [ meta + [ lesion_tool: tool ], prob, t1, transforms ] }
        )
        ch_versions = ch_versions.mix(TRANSFORM_PROB_TO_T1.out.versions.first())

        ch_t1_space_masks = ch_t1_space_masks.mix(
            TRANSFORM_MASK_TO_T1.out.warped_image.map{ meta, mask ->
                [ meta.findAll{ key, _value -> key != 'lesion_tool' }, meta.lesion_tool, mask ] }
        )
        ch_t1_space_probs = ch_t1_space_probs.mix(
            TRANSFORM_PROB_TO_T1.out.warped_image.map{ meta, prob ->
                [ meta.findAll{ key, _value -> key != 'lesion_tool' }, meta.lesion_tool, prob ] }
        )

        // ** SHiVAi labelled maps (PVS, lacunes, microbleeds) into T1w space, labels kept ** //
        // SHiVAi writes PVS and lacunes in FLAIR space (in T1w space when it only used the T1w),
        // and microbleeds in SWI space.
        ch_shivai_markers_space = ch_shivai_markers
            .branch{ _meta, _marker, dseg ->
                t1: dseg.name.contains('__space-t1_')
                swi: dseg.name.contains('__space-swi_')
                flair: true
            }

        ch_swi_t1_transform = ch_t1.join(REGISTER_SWI_TO_T1.out.forward_image_transform)

        TRANSFORM_SHIVAI_TO_T1(
            ch_shivai_markers_space.flair
                .combine(ch_t1_transform, by: 0)
                .mix(ch_shivai_markers_space.swi.combine(ch_swi_t1_transform, by: 0))
                .map{ meta, marker, dseg, t1, transforms -> [ meta + [ shivai_marker: marker ], dseg, t1, transforms ] }
        )
        ch_versions = ch_versions.mix(TRANSFORM_SHIVAI_TO_T1.out.versions.first())

        ch_shivai_markers_t1 = ch_shivai_markers_space.t1
            .mix(TRANSFORM_SHIVAI_TO_T1.out.warped_image.map{ meta, dseg ->
                [ meta.findAll{ key, _value -> key != 'shivai_marker' }, meta.shivai_marker, dseg ] })
            .branch{ _meta, marker, _dseg ->
                pvs: marker == 'pvs'
                lac: marker == 'lac'
                cmb: marker == 'cmb'
            }

        // ** Masks restricting the fused maps: brain mask and tissue (WM + GM) mask ** //
        // [ meta, [ restriction masks ] ] *just reminder for me right now will be skip after
        ch_restriction_masks = ch_brain_mask
            .mix(ch_tissue_mask)
            .groupTuple()

        // ======================================================================== //
        // ** Binary fusion                                                       ** //
        // ======================================================================== //

        // ** Gather the masks of every tool, per subject: [ meta, [ tools ], [ masks ] ] ** //
        // Sorted by tool name for reproducible inputs.
        ch_masks_per_subject = ch_t1_space_masks
            .groupTuple()
            .map{ meta, tools, masks ->
                def sorted = [ tools, masks ].transpose().sort{ pair -> pair[0] }
                if ( sorted.size() < min_tools ) {
                    log.warn "LESION_SEGMENTATION: only ${sorted.size()} tool(s) produced a lesion mask " +
                        "for ${meta.id} (min_tools is ${min_tools}): ${sorted.collect{ pair -> pair[0] }}."
                }
                [ meta, sorted.collect{ pair -> pair[0] }, sorted.collect{ pair -> pair[1] } ]
            }

        // ** Vote map: number of tools labelling each voxel as lesion ** //
        // scil_volume_math addition needs at least two images: a single mask is its own vote map.
        ch_vote_input = ch_masks_per_subject
            .branch{ _meta, _tools, masks ->
                single: masks.size() == 1
                multiple: true
            }

        SUM_LESION_VOTES(
            ch_vote_input.multiple.map{ meta, _tools, masks -> [ meta, masks, null ] }
        )
        ch_versions = ch_versions.mix(SUM_LESION_VOTES.out.versions.first())

        ch_votes = SUM_LESION_VOTES.out.image
            .mix(ch_vote_input.single.map{ meta, _tools, masks -> [ meta, masks[0] ] })

        // ** Restrict the vote map to the brain and tissue masks, when given ** //
        ch_votes_restriction = ch_votes
            .join(ch_restriction_masks, remainder: true)
            .filter{ item -> item[1] }  // drop masks without vote map
            .branch{ _meta, _votes, masks ->
                restricted: masks
                unrestricted: true
            }

        MASK_LESION_VOTES(
            ch_votes_restriction.restricted.map{ meta, votes, masks -> [ meta, [ votes ] + masks, null ] }
        )
        ch_versions = ch_versions.mix(MASK_LESION_VOTES.out.versions.first())

        ch_votes = MASK_LESION_VOTES.out.image
            .mix(ch_votes_restriction.unrestricted.map{ meta, votes, _masks -> [ meta, votes ] })

        // ** Keep voxels with at least the required number of votes ** //
        ch_min_votes = ch_masks_per_subject
            .map{ meta, _tools, masks ->
                def n_tools = masks.size()
                def min_votes = fusion_strategy == 'union'        ? 1
                              : fusion_strategy == 'intersection' ? n_tools
                              : fusion_strategy == 'majority'     ? Math.floorDiv(n_tools, 2) + 1
                              : Math.min(Math.max(fusion_min_votes, 1), n_tools)
                [ meta, min_votes ]
            }

        THRESHOLD_LESION_VOTES( ch_votes.join(ch_min_votes) )
        ch_versions = ch_versions.mix(THRESHOLD_LESION_VOTES.out.versions.first())

        // ======================================================================== //
        // ** STAPLE fusion                                                       ** //
        // ======================================================================== //

        // ** STAPLE estimates, per subject, the sensitivity and specificity of each tool and ** //
        // ** weights its mask accordingly: a tool that disagrees with the others (e.g. false ** //
        // ** positives) loses weight. It needs at least two masks: a single mask is kept.    ** //
        if ( options.run_staple ) {
            STAPLE_LESION_MASKS(
                ch_vote_input.multiple.map{ meta, _tools, masks -> [ meta, masks ] }
            )
            ch_versions = ch_versions.mix(STAPLE_LESION_MASKS.out.versions.first())

            ch_staple = STAPLE_LESION_MASKS.out.image
                .mix(ch_vote_input.single.map{ meta, _tools, masks -> [ meta, masks[0] ] })

            // ** Restrict the STAPLE probability map to the brain and tissue masks, when given ** //
            ch_staple_restriction = ch_staple
                .join(ch_restriction_masks, remainder: true)
                .filter{ item -> item[1] }  // drop masks without STAPLE map
                .branch{ _meta, _staple, masks ->
                    restricted: masks
                    unrestricted: true
                }

            MASK_LESION_STAPLE(
                ch_staple_restriction.restricted.map{ meta, staple, masks -> [ meta, [ staple ] + masks, null ] }
            )
            ch_versions = ch_versions.mix(MASK_LESION_STAPLE.out.versions.first())

            ch_staple = MASK_LESION_STAPLE.out.image
                .mix(ch_staple_restriction.unrestricted.map{ meta, staple, _masks -> [ meta, staple ] })

            // ** Keep voxels with a STAPLE probability of at least staple_threshold ** //
            THRESHOLD_LESION_STAPLE( ch_staple.map{ meta, staple -> [ meta, staple, staple_threshold ] } )
            ch_versions = ch_versions.mix(THRESHOLD_LESION_STAPLE.out.versions.first())

            ch_staple_mask = THRESHOLD_LESION_STAPLE.out.image
        }
        else {
            ch_staple = channel.empty()
            ch_staple_mask = channel.empty()
        }

        // ======================================================================== //
        // ** Probabilistic fusion                                                ** //
        // ======================================================================== //

        // ** Gather the probability maps of every tool, per subject: [ meta, [ tools ], [ probs ] ] ** //
        ch_probs_per_subject = ch_t1_space_probs
            .groupTuple()
            .map{ meta, tools, probs ->
                def sorted = [ tools, probs ].transpose().sort{ pair -> pair[0] }
                [ meta, sorted.collect{ pair -> pair[0] }, sorted.collect{ pair -> pair[1] } ]
            }

        // ** Mean probability map ** //
        // scil_volume_math mean needs at least two 3D images: a single map is its own mean.*just reminder for me right now sould be skip after
        ch_mean_input = ch_probs_per_subject
            .branch{ _meta, _tools, probs ->
                single: probs.size() == 1
                multiple: true
            }

        MEAN_LESION_PROBS(
            ch_mean_input.multiple.map{ meta, _tools, probs -> [ meta, probs, null ] }
        )
        ch_versions = ch_versions.mix(MEAN_LESION_PROBS.out.versions.first())

        ch_probmap = MEAN_LESION_PROBS.out.image
            .mix(ch_mean_input.single.map{ meta, _tools, probs -> [ meta, probs[0] ] })

        // ** Restrict the mean probability map to the brain and tissue masks, when given ** //
        ch_probmap_restriction = ch_probmap
            .join(ch_restriction_masks, remainder: true)
            .filter{ item -> item[1] }  // drop masks without probability map *note: this should not happen, but just in case
            .branch{ _meta, _probmap, masks ->
                restricted: masks
                unrestricted: true
            }

        MASK_LESION_PROBS(
            ch_probmap_restriction.restricted.map{ meta, probmap, masks -> [ meta, [ probmap ] + masks, null ] }
        )
        ch_versions = ch_versions.mix(MASK_LESION_PROBS.out.versions.first())

        ch_probmap = MASK_LESION_PROBS.out.image
            .mix(ch_probmap_restriction.unrestricted.map{ meta, probmap, _masks -> [ meta, probmap ] })

        // ** Keep voxels with a mean probability of at least prob_threshold ** //
        THRESHOLD_LESION_PROBS( ch_probmap.map{ meta, probmap -> [ meta, probmap, prob_threshold ] } )
        ch_versions = ch_versions.mix(THRESHOLD_LESION_PROBS.out.versions.first())

        // ======================================================================== //
        // ** Per-tool outputs, in T1w space                                      ** //
        // ======================================================================== //
        ch_tool_masks = ch_t1_space_masks
            .branch{ _meta, tool, _mask ->
                lstai: tool == 'lstai'
                samseg: tool == 'samseg'
                shivai: tool == 'shivai'
                wmhsynthseg: tool == 'wmhsynthseg'
            }
        ch_tool_probs = ch_t1_space_probs
            .branch{ _meta, tool, _prob ->
                lstai: tool == 'lstai'
                samseg: tool == 'samseg'
                wmhsynthseg: tool == 'wmhsynthseg'
            }

    emit:
        // Binary fusion
        lesion_mask           = THRESHOLD_LESION_VOTES.out.image                                       // channel: [ val(meta), lesion_mask ]
        lesion_votes          = ch_votes                                                               // channel: [ val(meta), lesion_votes ]
        lesion_tools          = ch_masks_per_subject.map{ meta, tools, _masks -> [ meta, tools ] }     // channel: [ val(meta), [ tools ] ]
        // Probabilistic fusion
        lesion_prob_mask      = THRESHOLD_LESION_PROBS.out.image                                       // channel: [ val(meta), lesion_prob_mask ]
        lesion_probmap        = ch_probmap                                                             // channel: [ val(meta), lesion_probmap ]
        lesion_prob_tools     = ch_probs_per_subject.map{ meta, tools, _probs -> [ meta, tools ] }     // channel: [ val(meta), [ tools ] ]
        // STAPLE fusion
        lesion_staple_mask    = ch_staple_mask                                                         // channel: [ val(meta), lesion_staple_mask ]
        lesion_staple_probmap = ch_staple                                                              // channel: [ val(meta), lesion_staple_probmap ]
        // Per-tool maps, in T1w space
        lstai_mask            = ch_tool_masks.lstai.map{ meta, _tool, mask -> [ meta, mask ] }         // channel: [ val(meta), lstai_mask ]
        lstai_probseg         = ch_tool_probs.lstai.map{ meta, _tool, prob -> [ meta, prob ] }         // channel: [ val(meta), lstai_probseg ]
        samseg_mask           = ch_tool_masks.samseg.map{ meta, _tool, mask -> [ meta, mask ] }        // channel: [ val(meta), samseg_mask ]
        samseg_probseg        = ch_tool_probs.samseg.map{ meta, _tool, prob -> [ meta, prob ] }        // channel: [ val(meta), samseg_probseg ]
        samseg_dseg           = ch_samseg_dseg                                                         // channel: [ val(meta), samseg_dseg ]
        shivai_mask           = ch_tool_masks.shivai.map{ meta, _tool, mask -> [ meta, mask ] }        // channel: [ val(meta), shivai_mask ]
        shivai_pvs_dseg       = ch_shivai_markers_t1.pvs.map{ meta, _marker, dseg -> [ meta, dseg ] }  // channel: [ val(meta), shivai_pvs_dseg ]
        shivai_lac_dseg       = ch_shivai_markers_t1.lac.map{ meta, _marker, dseg -> [ meta, dseg ] }  // channel: [ val(meta), shivai_lac_dseg ]
        shivai_cmb_dseg       = ch_shivai_markers_t1.cmb.map{ meta, _marker, dseg -> [ meta, dseg ] }  // channel: [ val(meta), shivai_cmb_dseg ]
        wmhsynthseg_mask      = ch_tool_masks.wmhsynthseg.map{ meta, _tool, mask -> [ meta, mask ] }   // channel: [ val(meta), wmhsynthseg_mask ]
        wmhsynthseg_probseg   = ch_tool_probs.wmhsynthseg.map{ meta, _tool, prob -> [ meta, prob ] }   // channel: [ val(meta), wmhsynthseg_probseg ]
        // Registration outputs
        flair_warped          = REGISTER_FLAIR_TO_T1.out.image_warped                                  // channel: [ val(meta), flair_warped ]
        flair_to_t1_transform = REGISTER_FLAIR_TO_T1.out.forward_image_transform                       // channel: [ val(meta), [ affine ] ]
        swi_warped            = REGISTER_SWI_TO_T1.out.image_warped                                    // channel: [ val(meta), swi_warped ]
        swi_to_t1_transform   = REGISTER_SWI_TO_T1.out.forward_image_transform                         // channel: [ val(meta), [ affine ] ]
        t1_to_flair_transform = REGISTER_FLAIR_TO_T1.out.backward_image_transform                      // channel: [ val(meta), [ affine ] ]

        versions              = ch_versions                                                            // channel: [ versions.yml ]
}
